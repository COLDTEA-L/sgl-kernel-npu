# A5 分层多路径 EP：融合 Dispatch / Combine

首次方案交流先读 [多路径 MoE：目标、方案、接入与收益](MULTIPATH_MOE_OVERVIEW.md)：用 Dispatch/Combine 流程图和关键代码差异说明价值与接入方式；具体接口和验收命令再看下方接入手册。

给 vLLM Ascend 接入开发者：先读 [多路径 MoE 接入说明](VLLM_ASCEND_INTEGRATION_GUIDE.md)，包含目标、配置开关、Python/C 接口、单机/多机替换边界，以及无需模型权重的验收步骤。

面向首次阅读者的完整设计说明见 [AIV + CCU 多路径 MoE 算子设计讲解](DESIGN_GUIDE.md)：包含当前单机/多机接入、Host 下发、planner 位置、AIV/CCU 握手，以及历史 `%6` 选槽思路与现行 primary 规则的区别。本文下方保留分层核心和历史验证说明；最新原生布局接入范围以设计讲解及 [CCU_NATIVE_TRANSPORT.md](CCU_NATIVE_TRANSPORT.md) 为准。

本分支 `feature/aiv-payload-pipeline` 新增 AIV 批量搬运与向量归并流水，验证入口见 [PAYLOAD_PIPELINE_VALIDATION.md](PAYLOAD_PIPELINE_VALIDATION.md)。默认构建 vector，`HEP_PAYLOAD_IMPL=scalar` 保留同分支对照；CCU 多路径和 IO die 转发不变。当前仅编译/CPU 验证，上卡正确性和收益待测。

本目录提供两个独立算子入口 `dispatch`、`combine`。每个入口调用 **1 个融合 AIV kernel + 1 个聚合 CCU kernel**；Host 不再逐 peer 提交，不再在运行阶段调用 HCCL AllGather。Dispatch 的 CCU 执行两轮计数交换和两轮 payload 传输；Combine 默认复用 Dispatch 计数，只保留一轮紧凑控制交换和两轮 payload 传输。HCCL 仍用于初始化 communicator、目录和固定地址交换。

目标 dtype 是 **MXFP8 E4M3FN + E8M0 scale 的 Dispatch / BF16 Combine**，另覆盖 BF16/BF16。FP32 C/Python 接口保留，但不作为默认硬件验收项目。CANN **9.3.0 / yuanwen_dsk** 是上机验证环境；构建脚本没有 9.2.0 版本锁。必须用运行容器自身的头文件和库原地重编译。

**证据边界：上一版 `98ceeef` 的 EP8 FP32 100 轮通过来自现场报告；不自动覆盖这次融合重写。新版在无卡 cam_lyw_92 中做编译与 CPU 回归，上机注册、跨 stream 握手、FP8/BF16 多卡数值及性能都需要重新验证。真实 EP32 尚未验证。** 完整上机命令见 [FUSED_VALIDATION.md](FUSED_VALIDATION.md)，本地验证记录见 [VALIDATION.md](VALIDATION.md)。

矩阵直接驱动的通信测试见 [MATRIX_VALIDATION.md](MATRIX_VALIDATION.md)：保留完整 rank→rank 数量，绕过 token/专家打包，复用生产的计数交换与 CCU builder。它不代表完整 MoE 回放。

## 执行流程

```text
Dispatch 专用 AIV：
  PackDispatch → [CCU 计数交换 → 仅偏移/容量检查 → CCU 首副本发送]
  PackExpand   → [CCU 计数交换 → 节点内多路径 planning → CCU 分发]
  Expand 到专家输入位置 → 返回

Combine 专用 AIV：
  PackCombine → [复用 Dispatch 阶段 2 计数的转置 → CCU 交换新预算/错误 → 多路径 planning → CCU 汇集]
  PackReturn  → [复用 Dispatch 阶段 1 计数的转置 → 偏移/容量检查 → CCU 地址/错误握手 → 跨节点返回]
  Finish 最终归并 → 返回
```

方括号中的步骤是 device 内部握手，不是额外 kernel 启动。多路径只在 Dispatch 阶段 2 / Combine 阶段 1 使用。`--direct-only` 使用同一个融合执行器，只关闭候选搜索和 alternate payload，作为公平的成本对照。

首副本归属：目标逻辑组等于源 rank 所在组时，首副本留在源 rank，即使源 rank 没有选中专家；其他组仍以该 token 在该组的第一个选中专家 rank 为 primary。因此 EP8 / group-size=8 的 hot（所有专家在 rank 0）在 Dispatch 阶段 2 形成 `1..7 → 0`，Combine 阶段 1 形成 `0 → 1..7`，可以搜索同节点 L0+L1。此前将本组首副本也发给 rank 0，导致流量落在不规划的阶段，是 hot 零分流的原因；不能由此推断 L1 与 L0 共用同一资源。

该规则不依赖 world=8，EP32 的本组流量同样适用，远端组的去重/归并保持不变。EP8 的 group-size<8 是逻辑分组功能测试：跨逻辑组的首副本仍走基础路径，不等同 group-size=8 的性能测试。修正没有增加下发、计数轮次或 gate；仍保留两阶段 pack/归并与自拷贝。L1 路径可用或有分流都不等于端到端必然加速；多个 hot 流共享 L1 RX/TX，当前采用本机完整计划的峰值比较，须分别报告模型收益与实测时延。

两个 AIV 入口有各自的 pack/归并顺序；共用编译内联函数，以及同一 CCU 字节传输构建函数。初始化注册两个固定握手程序，运行时每个算子只启动其中一个。这种代码/资源复用不会增加算子调用或 Host 下发。

## 可选单机单组阶段收缩

`HEP_SINGLE_GROUP=1` 且所有rank位于同一节点、同一逻辑组、使用indexed映射时，
Dispatch直接打包到目标rank，Combine一次返回源rank后归并；省掉只到self的首/末阶段。
CCU多路径、IO-die转发和完整算子边界保留，每方向1 AIV+1 CCU启动，pair epochs由7降为4。
默认仍为两阶段；多机EP16/32/64/128或多逻辑组自动回退，不把单机优化套到跨机去重上。
验证及同提交性能对照见 [MOE_NATIVE_REPLAY_VALIDATION.md 第2e步](MOE_NATIVE_REPLAY_VALIDATION.md#2e-单机单组一阶段先回归再与两阶段原生对照)。
仅完成服务器Docker CPU等价检查及设备编译，尚无该特化的NPU性能证据。

## AIV / CCU 协议

- 计数行和 CCU metadata 传输按 64B 对齐，padding 清零。初始化时注册 arena，交换每 rank 的 arena 地址与 token；为每 peer 预约 5 个 XN（源地址、接收地址、直连字节数、alternate 字节数、路径索引），另有公共 epoch/done、命令模式、错误状态和 CKE gate。
- 需要 metadata 的阶段，AIV 写本地计数行或 64B 控制行、发布 epoch 和 gate；CCU 先互换 ready，保证各 AIV 已 flush 本地行，避免矩阵相邻行共享 cache line 导致覆盖，再批量写远端矩阵行，等待发送和接收完成，写 Done。
- AIV 读到 Done 后计算偏移/容量；需要多路径的阶段才搜索候选。一次性发布全部 peer 命令并再次通知 CCU。
- CCU 互换接收地址与错误状态，确认所有 rank 无错误后，发起各 peer 的 direct/alternate Write，再等待完成；发送并等待全部 peer 的 payload completion，才写 Done。
- 控制通道只使用索引 0–3：ready / metadata / address+error / payload。地址与错误分别写槽 2 的 mask=1、mask=2，接收端一次等待 mask=3，确认两者都到齐才读变量并发送 payload。不能用同一 bit 连续通知两次来计数。阶段结束的双向 payload 握手保护下一阶段的槽位/变量复用。只有基础通道使用通知，alternate 只搬数据；SDK 决定实际通知资源分配，不能把 notifyNum 当作 CCU 可自由扩容的申请量。metadata 和 direct 的本地完成事件顺序复用。
- Dispatch 消耗 4 个严格递增 epoch；Combine 默认消耗 3 个，一轮共 7 个。关闭计数复用时 Combine 消耗 4 个，一轮共 8 个。payload 为零的 rank 仍参与控制协议。超时后不能继续复用该 communicator，需要结束这一组进程重新启动。
- AIV 和 CCU 在不同 stream 上运行；不依赖 sleep，不以同 stream 顺序代替 XN/CKE 握手。AIV kernel 退出前等待最终传输完成。

helper 使用最终目标地址的 EID Write，不分配应用层 relay payload HBM 缓冲。首副本接收卡与归并卡仍有必要的 HBM 工作区。

## 本版范围及性能口径

| 项目 | 融合版实现 |
|---|---|
| 每算子显式启动 | 1 AIV + 1 CCU，独立于 peer 数量 |
| 多路径 planning | 每算子最多 1 次；direct-only 为 0 |
| 运行阶段 HCCL 调用 | 0；必要计数交换改由 CCU 实现 |
| metadata 通信 | Dispatch 两轮全 EP 计数；Combine 默认零计数交换 + 一轮 64B/rank 预算/错误控制，尚未压成节点摘要 |
| AIV 并行 | Dispatch / Combine 独立配置 1/2/4/8/16 blocks，默认 1/1；不增加 kernel 启动 |
| planner 放置 | 每 rank 的 AIV 重放本物理节点相同的选择过程；不搜索其他节点的流 |
| planner 范围 | 机内纯 L1 使用 UB 排序注水；helper 等一般图用有界搜索；均比较 direct / 固定 50% 候选，字节数取当前 dtype |
| 批量传输 | 多 peer payload 在等待完成之前发起；不存在 Host 逐 peer Submit/Wait |
| 背景预算 | 调用方提供的同窗 TX/RX 字节数；不是硬件流量计的自动采集 |
| 额外量化 | BF16 输入转 MXFP8 时仍调用独立官方量化算子；预量化输入不增加量化下发 |

本版选择每 rank 重算本节点的小计划，避免新增 leader 计划广播与屏障。没有实现“仅节点 rank 0 计算后把计划分发给其余卡”。同节点各 rank 使用相同矩阵、路径目录和确定性顺序，因此得到一致的节点资源分配。

本轮加入计数复用及多核 Pack/Expand/归并。core 0 准备路由描述符、计数和归并索引，数据工作按互不重叠的 512B 输出区间分给全部 blocks；归并保持固定贡献顺序，不用浮点原子操作。描述符准备与 planning 仍为单核。默认 vector 数据路径采用 MTE 批量复制、fanout 源块复用、1024 元素向量归并以及输入/输出双缓冲；scalar 构建保留旧逐字节/逐元素处理作对照。阶段间仍有明确边界，尚无分块 CCU 传输与打包/归并重叠，也没有与专家 GEMM 的重叠。**不能根据两次启动声称已经复现模拟器约 18% 的收益。** 应先测 direct-only 对 multipath，再与生产算子做同 dtype、同路由、同计时范围对照。

Python 适配器为处理 torch_npu host task queue，会同步 producer 并分配输出，适合正确性验证。`benchmark_fused.py` 预分配并直接调用 C API，分别报告 ACL event 与 Host enqueue+等待时间；不把初始化、量化或假专家计算算进通信微基准。真实模型性能仍需要计入这些部分。

## 动态选路：本机瓶颈与 50% 候选

当前阶段的计数、dtype 字节数和 TX/RX 背景预算组成资源负载。规划目标是**当前物理机器**所有本地 L0 有向边及 L1 TX/RX 资源的最大 `Time(load, capacity)`，不受其他机器无关瓶颈否决。固定跨机流量占用本机 TX/RX 的部分仍计费；只改变本机内的可选路径。

每次比较全 direct、固定 50% 候选和动态目标。固定候选按目录第一个合法 alternate 分出半数（向下对齐 64B），无候选的流保留 direct；它是当前真实目录上的对照，**不是模拟器八独立端口表的复现**。纯 L1、均匀容量、每机≤8卡时用 UB 排序注水；非均匀 L1 用参考二分；含 helper 的一般图依次尝试基线峰值的 50%、75%、87.5%、93.75%、96.875%、98.4375%。只有完整方案降低本机峰值并优于固定候选才替换。失败的部分方案不发布；最终峰值不高于 direct 或固定候选。一般图的有界搜索不保证全局最优；搜索失败不证明不存在更优方案。

`execution_metrics()` 新增 `model_peak_before/after`、`half_split_peak`、`selected_policy`（0 direct / 1 固定半分 / 2 动态）、`plan_accepted`、`node_alternate_flows`。它们是本机聚合指标，同机各 rank 相同，不能跨 rank 累加。峰值是归一化服务量，不是微秒；不包含 AIV 规划、pack/归并或握手时间。实际净收益仍用第 6 步测量。

**端口边界：** 当前 L1 使用 rank graph 的聚合 EndpointDesc（现场所称 pgeid），无指定组内物理成员口的参数。每卡只有一个共享 L1 TX/RX 资源槽，初始容量 1000；七个 peer channel 不代表七份独立带宽。旧 EP8 `a5_ccu_graph_l1_policy.py` 同样采用 `shared_endpoint_group_conservative_1x`，并标记 `physical_single_port_verified=False`。此版不尝试构造 graph 外单口 EID，不要求 hot 实现性能收益；hot 只作为正确性、资源竞争及回退用例。正常 spread 与后续真实路由是性能重点。

聚合端点可以利用多路径带宽；不可选成员口不等于无法加速。后续容量标定应测同一端点组的单流、多 peer 并发、fan-in/fan-out 和双向吞吐，统一计入共享 TX/RX，不能将每条 channel 的单测吞吐相加。当前 runtime 仍将全部容量初始化为 1000，尚无实测聚合容量输入接口；不要通过改大常量宣称获得收益。校准后保留 direct / 50% / 动态三个候选，跨机基流量作为本组已占用预算。

MoonEP 对比模拟的 50%/50% 档有 16.01% 算子降幅（额外取数预算下 15.74%），但使用 eight-port/seed 17、每有向边 50 GB/s 及流水/成本假设。它支持保留分流候选，不能作为当前聚合端点实现的收益下界。参考模拟仓库 `experiments/moonep-server/README.md`。

## EP 与 dtype

EP size 来自 communicator，不硬编码 8/32。物理 `nodes` 与逻辑 `groups` 分开：单机 EP8 可以用 group-size=4/2 检验两级语义，真实 EP32 使用四节点、每节点八 rank。group 不得跨物理节点。

XN、CCU event、指令和 channel 资源随 EP/candidates 增长。EP64/128 有 CPU 语义覆盖，不代表单聚合 CCU 程序在对应硬件一定可注册；资源不够会明确报错，不静默串行降级。当前真实跨机后端需要 rank graph 中可用的 UB_CTP 基础链路，并非任意 RDMA 集群均可运行。

每个 rank 使用自己本地的 IO die，现场八卡曾验证 `0,0,0,0,1,1,1,1`；该数组不是所有机器的默认拓扑。必须核实物理卡顺序再填写 `--dies`。

混合 dtype 的 vLLM DeepSeek V4.1 prefill 源码依据、scale 形状与 BF16 分层舍入规则见 [DTYPES.md](DTYPES.md)。本目录没有接入真实 GMM / MegaMoE，也不承诺与仅最终一次 BF16 舍入的算子逐位一致。

## 计数复用与 AIV 档位

Python 构造参数：`dispatch_aiv=1, combine_aiv=1, reuse_counts=True`。两方向可独立选择 1/2/4/8/16，例如 Dispatch=4、Combine=8；配置必须在所有 rank 一致，且不得超过设备可用 Vector 核数。核心数增加只改变同一个 AIV kernel 的 block 数。

测试及微基准使用 `--dispatch-aiv 4 --combine-aiv 8`；`--no-reuse-counts` 恢复 Combine 两轮完整计数交换，作为同执行器对照。默认保守地保持 1/1，待实测决定部署档位。

复用只适用于本 handle 当前一对 Dispatch→Combine 的计数与映射，不跨 batch 使用旧路由。缓存有代际校验，并将 Combine 实际打包记录数与缓存转置逐项比较；不匹配报错。按 Combine dtype 重新计算字节数、偏移和计划，不能沿用 FP8 Dispatch 的字节长度或 helper 选择。第一阶段每 rank 交换最新 TX/RX 背景预算、错误和代际共 64B；第二阶段错误检查并入原有接收地址握手，不独立交换计数。

上机档位正确性见 [FUSED_VALIDATION.md 第 3a 步](FUSED_VALIDATION.md#3a-计数复用与-aiv-档位正确性)，性能扫描见第 6a 步。CPU 等价性不能证明 NPU 多核屏障、缓存可见性或性能收益。

## 通知槽兼容性修复

现场反馈 `354aeb3` 在 CANN 9.3.0 注册 CCU 程序时出现 `GetLocCkeByIndex index[4] size[4]`。源码确实使用了第五个通知槽，这是该版本的协议兼容性回归；编译/ABI 加载不能发现实际建图时的越界。日志只证明现场通道具有四个本地 CKE，不证明所有 SDK/硬件均有相同上限。

[HcclChannelAcquire 官方说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/commopdev/hcclopdevapi_07_0054.html)指出 CCU 的通知数量不能由外部配置；该旧版文档的默认数量也不能替代现场可访问索引。[官方 CCU 示例](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/commopdev/docs/en/comm_op_dev_guide/ccu_comm_op_dev/algo_exec.md)展示了多个变量共享一个 CKE、使用不同 bit，并等待组合 mask 的用法。本版据此压回四槽，保留完整错误控制，不试探增大 notifyNum。

注册成功后应打印 `notify_slots_used=4 address_error_mask=3`；它表示程序使用的槽数和等待掩码，不宣称测得 SDK 实际分配数。现场仍需重新验证注册、双卡/EP8 数值、计数复用开关、错误传播及多轮槽位复用。

## 流同步超时诊断

注册通过并不证明运行时握手通过。`17573cc` 的现场反馈是双卡/EP8 BF16 流同步超时，尚未确认根因。“PayloadOnly 没有 Signal”的解释遗漏了 Exchange 末尾无条件发布 payload gate；该模式的一次 Signal 对应 CCU 阶段入口的一次 Wait。0 条 HEP_ITER_PASS 只说明没有完整迭代通过，不能区分 Dispatch 与 Combine。

新增 `--trace-progress` 主机边界日志，以及可选 `HEP_DEBUG_WAIT_POLLS` 的 AIV 有界等待和 CCU 阶段快照。诊断默认关闭；不改正常协议的 gate 数、epoch 数或下发次数。诊断超时后必须结束进程，不复用句柄。运行方法和字段解释见 [FUSED_VALIDATION 第 2b 步](FUSED_VALIDATION.md#2b-已注册但流同步超时先定位不能按-pass-行数猜阶段)。当前是定位版本，不宣称修复了现场超时。

## 首阶段等待异常：固定握手程序版本

现场 `c385e2c` 在 100K/1M 轮询下重复观察到 rank 0 停 ready（step 4、expected=1），rank 1 停地址/错误等待（step 12、expected=2、seen_epoch=1）。这些证据将异常缩小到首次 Dispatch，但不能证明 ready 丢失：正常 metadata 流程还要求对端 metadata 完成后才能发布 Done。快照 `command` 是 AIV 当前写入值，不是 CCU 锁存命令，不能据此断言 rank 1 在入口选择了 PayloadOnly。

本轮移除控制握手次数的运行时 CCU 命令分支，注册两个固定程序：

- `HierarchicalEpFullCounts`：两个阶段都固定计数交换→payload。供 Dispatch 和关闭缓存的 Combine 使用。
- `HierarchicalEpCachedCombine`：第一阶段固定 64B 控制交换→payload；第二阶段固定仅 payload。

两程序各自单独 RegisterStart/End，共用预约的 XN/CKE 和通道，注册后检查公共控制 XN、peer XN、CKE 及诊断 XN 的地址稳定。`kernels=2 static_profiles=1` 表示初始化程序数，**每次算子仍只有 1 AIV + 1 CCU 启动**。正常 sequence 仍为一对算子 7，关闭缓存为 8。Host 只根据算子种类和初始化配置选择固定握手程序，不收集运行时流量，不替 AIV 选 helper。命令 XN 留作诊断，CCU 不再用它决定是否等待 metadata/payload gate。

这是针对异常阶段推进的候选修正和简化，未证明它就是现场根因；注册、数值及等待是否恢复需按 FUSED_VALIDATION 第 2c 步上卡确认。

## XN/CKE 发布恢复与本地连续握手探针

`71fbf55` 现场快照显示 AIV 尚在首阶段等待 epoch=2，而 CCU 已到 phase=1/step=2。FullCounts 中这实际上是等待第三个 gate（第二阶段的计数 gate），不是等待 epoch=2 的 payload gate。该组合不能简单解释为第二个 gate 丢失；同样，停点变化本身不能证明前一次候选修正已解决某个根因。

与现场已报告 EP8 通过的 `98ceeef` 对比，融合版将每个 XN/CKE 的 `Flush → scalar store → Flush` 改成了批量 XN store 后统一 Flush。当前恢复所有寄存器写入的逐项发布序列，包括初始化、peer 参数、Epoch 和 CKE；保留 HBM 发布顺序。SDK 对每个预约资源分别取得设备映射地址，不能未经验证把它当作普通 HBM 缓冲批写。旧值/映射别名的具体硬件机制尚未证实，不能仅凭现有快照宣称根因已确定。

增加 `--mailbox-probe-rounds 4|64`：创建正常通信环境后，每 rank 单独运行一次 AIV + 一次 CCU，连续进行指定次数的 XN 值发布→CKE→CCU 回显与 Done→AIV 检查。探针直接复用生产 WriteSlot/Signal/Await；执行阶段没有 peer payload 或 peer Notify，初始化仍有 communicator/目录交换。使用独立的新进程运行，必须设置 HEP_DEBUG_WAIT_POLLS；成功后只关闭 handle，不在同一 handle 上继续 Dispatch。探针额外注册的程序仅在调用探针时创建。

正常每算子启动次数仍为 1 AIV + 1 CCU，但逐项缓存维护恢复了控制侧开销；不能沿用批量发布时的性能预期。先验证正确性，再研究有 SDK/硬件依据的发布优化。复测见 FUSED_VALIDATION 第 2d 步。


## CCU 自拷贝重叠与动态比例（matrix-comm-test-wip）

本版把 `Plan()` 里的 AIV 标量自拷贝迁移到 CCU grouped copy：先提交远端写，再做本地拷贝，最后统一等待；Dispatch、Combine 和矩阵微基准共用这条路径，不增加 kernel 下发或 gate。AIV 仍负责规划及必要的 pack/量化/归并。

仅共享 L1 TX/RX、容量=1000、每机≤8卡的拓扑默认用 compact planner：初始化缓存拓扑，每轮默认使用32位寄存器排序注水，超范围回退64位compact，合计2112B UB工作区，取消8轮HBM二分和世界大小的计划表重建；非均匀容量及helper保留参考规划。EP8/16/32/64/128仍按物理节点规划，跨机固定流量与背景继续占本机TX/RX预算。固定半分仍是候选基线，不硬编码所有流1:1。模型最优不等于物理性能最优。

本轮按 [MATRIX_VALIDATION.md](MATRIX_VALIDATION.md) 第1、2、2a、3、4a步验证；完整 MoE 回归继续使用 FUSED_VALIDATION 对应步骤，保持当前分支。开发端无 NPU，编译和CPU测试不能替代上卡证明。


Planner开销隔离：矩阵入口新增 `--planner-ablation`，按 direct / plan_only / multipath / multipath / plan_only / direct 测量。`plan_only` 完整运行AIV规划但发布全direct，保留候选指标并单独读回实际发布的命令。按 [MATRIX_VALIDATION.md 第4b步](MATRIX_VALIDATION.md#4b-planner-开销三组对照本轮重点) 获取 B−A、C−B、C−A；不要把端到端消融差值称为纯planner kernel耗时。新增API `hep_matrix_run_mode`，旧 `hep_matrix_run` 的0/1语义保持不变，需重编译两个库。

最新优化和低于10µs的验收目标见 `MATRIX_VALIDATION.md` 第4d步；`--compact64-planner` 可选择上一版64位compact，`--reference-planner` 可关闭compact作对照。`--profile-planner` 仅用于设备分段ticks诊断，不能代替无profile性能验收。7eba4f75上卡B−A仍为11–26µs，新版是否低于10µs需CANN9.3实测。初始化 `HEP_PLANNER_PROFILE compact_l1=1` 只表示选择了该实现，不表示性能达标。

已从用户确认的 f3long_mooncake_256 token路由恢复259组EP8/32/64逐专家记录矩阵，位于 `fixtures/f3long_mooncake_256/`。8卡直接使用 `steps_ep8.json`，按 `MATRIX_VALIDATION.md` 第3b节执行；无需实验机原始dump。来源、映射、SHA及模拟器逐元素核对结果随文件提供。

生产 AllToAllV 基线和 HEP direct/multipath 的共同计时边界见 [VLLM_BASELINE_VALIDATION.md](VLLM_BASELINE_VALIDATION.md)。新增脚本直接调用安装的 vLLM Ascend token dispatcher；HEP 对照包含量化、专家排序和逆排序，不与旧预量化 C API benchmark 混算收益。

完整 Dispatch + Combine 的 f3long 真实 token 路由回放（非通信微基准）：见 [REAL_MOE_VALIDATION.md](REAL_MOE_VALIDATION.md)，第 1 步编译/审计，第 2 步 EP8 冒烟，第 3 步全量性能，第 4 步汇总。

当前推荐：真实 f3long 的原生 vLLM Ascend 自动基线 / HEP direct / HEP multipath 对比，见 [MOE_NATIVE_REPLAY_VALIDATION.md](MOE_NATIVE_REPLAY_VALIDATION.md)。每个 dtype 单次 torchrun，跨调用复用 CCU 注册，匹配量化与专家布局边界。
