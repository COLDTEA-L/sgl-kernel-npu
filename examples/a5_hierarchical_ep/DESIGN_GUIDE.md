# AIV + CCU 多路径 MoE 算子设计讲解

本文面向第一次接触实现的读者，按“模型交给我们什么 → Host 下发什么 → Device 如何做计划和通信 → 如何返回结果”解释设计。

**代码基准：** `sgl-kernel-npu` 的 `feature/dsv41-ccu-transport`，实现提交 `2cbafbc3159fa05245f490f12925a445ecaf79d9`；模型接入对应 vLLM Ascend 提交 [`40e136b1b`](https://github.com/COLDTEA-L/vllm-ascend-v41-private/tree/40e136b1bac8c635c0466a8e1c0817ca35004b68)，基于 `f171c530`。文中的“当前实现”指这些版本。历史方案和尚未完成的优化会单独标明。

**验证边界：** 既有内核与微基准的现场结果不能自动覆盖新接入。新原生布局传输接口已完成服务器 Docker CPU 检查及 CANN 编译，仍需 NPU 注册、正确性和性能验证；真实多机 EP32 尚未据此宣告通过。操作步骤见 [CCU_NATIVE_TRANSPORT.md](CCU_NATIVE_TRANSPORT.md) 及其中链接的接入文档。

## 1. 先讲清楚：我们优化的是哪一部分

MoE 为每个 token 选择若干专家。以 top-k=6 为例，每个 token 有六个专家槽，每个槽包含专家编号和权重。专家分布在 EP 组的不同 rank 上。

一次完整执行可以拆为：

```mermaid
flowchart LR
    R["模型 Router 生成 top-k 专家和权重"] --> D["Dispatch: 把 token 送到专家输入位置"]
    D --> G["专家 GEMM / MLP"]
    G --> C["Combine: 按来源 token 加权归并"]
    C --> O["输出回到来源 rank"]
```

我们不修改 Router 选择哪些专家，也不修改专家计算。多路径改变的是**已经确定的发送方与接收方之间，字节经哪条通信路径到达**。跨机去重和节点归并进一步减少同一 token 的重复跨机传输。

当前有两条接入路径：

| 接入场景 | 数据处理由谁完成 | 统计/计数 | payload 通信 |
| --- | --- | --- | --- |
| 单物理机，例如常见 EP8 | 原生 vLLM Ascend 的排列、量化、专家排序、逆排列、加权归并 | 保留原生 HCCL AllGather | 替换为 CCU direct / multipath；scale 也走 CCU |
| 多物理机，例如 4×8 卡 EP32 | 分层内核做去重、fanout、节点归并；复用原生量化和专家布局算子 | 分层内核内部用 CCU 交换计数/控制 | 跨机和机内全部使用 CCU |

初版模型接入限定独立 prefill worker、TP=PP=PCP=1、eager 执行、静态连续专家放置，不支持 EPLB/LoRA；EP 可变不代表这些模型执行配置也已全部支持。

单机不再强行使用我们自己实现的完整数据处理链。多机需要保留分层语义，不能只把所有阶段替换成扁平 AllToAllV 后宣称仍有节点去重。

**按物理节点映射选择路径，不按 `EP > 8` 猜测。** EP8 也可以分布在两台机器；EP16/32/64/128 不固定写死。接入层把一个物理节点设为一个去重组，核心接口也允许同一物理节点划分多个逻辑组用于功能测试。后者不等于真实跨机环境。

## 2. 术语及职责：三个容易混淆的“选择”

| 名称 | 含义 | 谁决定 |
| --- | --- | --- |
| 专家选择 | token 的六个目标专家及权重 | 模型 Router；不是通信 planner |
| primary / 首副本接收者 | 一个目标节点内，哪张卡先接收这个 token 的跨节点副本 | Device 去重规则，逐 token、逐目标节点确定 |
| 通信路径选择 | `rank s → rank d` 的字节中，多少走 direct，多少走 alternate，以及选哪个合法候选 | AIV 上的通信 planner |

Host 可以加载静态的“专家→rank”放置关系，但当前批次 top-k 到目标 rank 的转换和去重在 Device 路径完成；不能据此说第一步由 rank 0 CPU 逐 token 规划、第二步再由 rank 9 CPU 规划。

另外几个基础概念：

- **rank**：EP 组中的逻辑进程/设备编号；rank 9 通常对应一张 NPU，但编号本身不说明物理节点或 IO die。
- **AIV**：NPU 的 Vector 核。除了向量计算，还有标量控制、循环、分支、地址计算和内存读写能力，因此可以运行小规模 planner。不是 AI CPU（AICPU）。
- **AIV block 0 / core 0**：当前 rank 的 AIV kernel 中承担控制职责的 block；不是“整机 0 号卡”。
- **CCU**：执行预先注册通信程序的设备侧通信引擎。AIV 发出执行命令后，CCU 按通道搬运字节并报告完成。
- **XN**：这里指 CCU 可寻址的变量槽，用于地址、字节数、路径索引、epoch、Done 等控制值。
- **CKE / gate**：CCU 事件/通知资源。AIV 置位 gate，CCU 的 EventWait 等待该通知。它不是一份流量矩阵，也不是无限深度的消息队列。
- **HBM**：NPU 设备内存，存 token、接收区、计数、反向映射等。不同机器并没有普通 CPU 意义上的共享内存。
- **EID / endpoint**：用于建立具体通信路径的端点描述。候选 EID 与通道在初始化时由 Host 获取、校验并注册；运行时 AIV 选择路径索引。
- **HEP**：代码中 Hierarchical EP（分层专家并行）的命名缩写，不是另一套模型或硬件。

### 2.1 primary 与 helper 不是同一个角色

`rank 0 → rank 9 → rank 10` 中，rank 9 是 primary：它接收 token、读取路由元数据，再产生发往 rank 10 的正常 fanout 记录，因此要使用自己的 HBM。

`rank 9 → helper → rank 10` 中，helper 是 alternate 路径的中转位置。设计利用已注册的 IO-die/EID 转发路径，不要求 helper 的 AIV 收 token 后再发，也不分配应用层 helper payload HBM 缓冲。

**“中转不落 HBM”只约束 helper 转发，不等于整条 Dispatch/Combine 都没有 HBM 读写。** 来源、最终接收者、primary、归并工作区依然需要 HBM；新单机接入还包含 PyTorch 缓冲区与 CCU 注册 arena 之间的本地 D2D staging。

## 3. Host 初始化与每次调用：哪些事情只做一次

### 3.1 一次性初始化

每个 EP rank 的 Host 都创建自己的运行时，不是 rank 0 的 CPU 替所有卡创建执行计划。

初始化主要完成：

1. 检查 EP rank、物理节点、每 rank 的 die、dtype、最大 token 数和 capacity 等配置一致。
2. 建立 communicator，分配并注册 send/recv arena，取得通信所需的内存访问令牌。这里的令牌不同于模型的 token。
3. 查询 rank graph 的连接，建立基础路径、可用 L1 路径，以及 manifest 明确提供的 helper 候选。
4. 校验本端 die、双向 EID 绑定、候选合法性；不能假设所有卡使用同一个编号的 die。
5. 交换固定地址、访问令牌和路径目录。此处允许使用 Host 参与的 HCCL 初始化通信。
6. 分配共享 XN/CKE，注册 CCU 程序；记录 AIV 能访问的变量/事件映射地址。
7. 检查拓扑是否可使用 compact planner，并缓存**静态拓扑**。不缓存下一批 token 的动态流量计划。

当前运行时先注册三个已有 profile：FullCounts、CachedCombine、SingleStage。原生布局接入再注册一个 known-counts profile，故初始化有四个 profile。这不是每次调用四个 kernel。

CCU 注册时确定的是“先等哪个 gate、是否交换计数、如何发布地址、如何完成通知”等程序结构。每次调用的地址、长度、分流比例和路径索引仍由 AIV 更新。

### 3.2 一次算子调用的 Host 职责

分层 Dispatch / Combine 的 C API 每方向各做：

```text
Host: 先提交本方向的 CCU 程序（它可以先等待 gate）
Host: 再提交融合 AIV kernel（准备数据、发 gate、等 Done、继续下一阶段）
Device: 两个执行体通过 XN/CKE 协作直到完成
```

Host 传入当前输入/输出指针和运行参数，不会在 Dispatch 半途收到 rank 9 的流量矩阵、计算 helper 后再次下发计划。原生处理仍可能把 split 数量传到 CPU 用于分配缓冲区；多机适配也会读取动态专家行数。这些 Host 数据管理操作不等于 CPU 在计算逐 token 转发表或选择 helper。

“先提交 CCU”是本实现采用的启动顺序；正确性的关键仍是明确的 gate/Done 协议及内存可见性，不应仅凭“谁先 launch”推断某次通知必然丢失。

上下文和 CCU 注册跨调用复用。之前测试脚本每次重新 torchrun 引起的几十秒开销，不是稳态单次算子的延迟。初始化、单次算子耗时和整套测试墙钟时间必须分别报告。

## 4. 多机 Dispatch：以 rank 0 → rank 9 / 10 为例

假设 EP32，节点 A 为 rank 0–7，节点 B 为 rank 8–15；一个来源于 rank 0 的 token `t` 有专家位于 rank 9 和 rank 10。暂设该 token 在节点 B 的第一个有效专家槽落在 rank 9。

### 4.1 完整流程图

图中每个大框是一张卡对应的 rank，内部区分 Host、Device、AIV 和 CCU。**rank 0、rank 9、rank 10 都在第 1 步由自己的 Host 下发**；接收方也必须启动 AIV / CCU，参与计数、接收地址、错误与完成握手。实际是全部 EP rank 都参与，零 token rank 也不例外。

![多机 Dispatch：三个 rank 内的 Host、AIV、CCU 及编号执行步骤](diagrams/dispatch-rank-flow.svg)

| 步骤 | 参与者与执行位置 | 对这个 token 做什么 |
| --- | --- | --- |
| ① | 所有 rank 的 Host → 本卡 Device | 每个 Host 先提交本卡 CCU Dispatch，再提交本卡融合 AIV Dispatch；图中 ①a / ①b 是这两次提交。各 Host 不要求在同一个时刻提交，但必须参与同一次 collective。 |
| ② | rank 0 AIV；其他 rank 同时准备各自输入 | 按 token、目标节点去重和打包，确定节点 B 的 primary 是 rank 9，保存 rank 9 / 10 的专家路由。 |
| ③ | 所有 rank 的 CCU ↔ 本卡 AIV | CCU 交换第一阶段计数；完成后 AIV 计算发送 / 接收偏移和容量，写 XN、置 gate。此阶段不搜索多路径。 |
| ④ | rank 0 CCU → rank 9 CCU / 接收 HBM | 基础跨机通道发送一个首副本。CCU 完成后更新 Done，rank 9 AIV 才继续消费收到的记录。 |
| ⑤ | rank 9 AIV | 读首副本中的专家路由，构建到 rank 9、10 的 fanout 记录及第二阶段计数。CPU 不需要解析这张转发表。 |
| ⑥ | 所有 rank 的 CCU | 交换第二阶段计数，在各卡 HBM 中形成本阶段流量矩阵。图中省略全 EP 的计数交换连线。 |
| ⑦ | 每个 rank 的 AIV block 0 → 本卡 CCU | 根据同一矩阵求解本物理节点计划。rank 9 与 rank 10 都计算节点 B 的计划，但各自仅通过 XN / gate 发布自己的发送行；没有 rank 9 CPU 再下发 planner。 |
| ⑧ | rank 9 CCU → rank 10 CCU / 接收 HBM | 按计划执行 direct + alternate 分段传输；给 rank 9 自己的部分走本地数据处理 / 自拷贝路径。 |
| ⑨ | rank 9 / 10 AIV，随后接入层原生布局算子 | 根据本地专家槽展开输入、保存 Dispatch 反向映射，再完成专家排序，供后续专家计算使用。 |

**读图约定：**编号表示这条 token 路径的先后依赖，不表示九次 Host 下发。②–⑨ 的核心流程在第 ① 步已提交的融合 AIV / CCU 程序内推进；末尾原生布局操作由接入层另行提交。灰色虚线是控制，青色实线是 payload。每个 Device 内的 `XN / gate → CCU → Done / epoch → AIV` 会在不同阶段反复使用，具体握手见第 7 节。

这里只画了 `0→9→10` 这一条数据路径：rank 0 也参与第二阶段，rank 10 也参与第一阶段，只是示例 token 在这些位置没有对应的远端发送。alternate 可能经过其他 helper 的 IO die，图中未展开；**rank 9 是接收首副本并执行 fanout 的 primary，不等同于不落 HBM 的 IO-die helper。**

### 4.2 阶段一：跨节点只发送一个首副本

rank 0 的 AIV 扫描 `t` 的目标专家列表，识别出节点 B 被选中。即使六个专家槽中有多个落在节点 B，跨节点也只生成一个发往 B 的记录。

当前 primary 规则见 `indexed_plan.h::PrimaryFor`：

- 目标节点是来源节点：primary 留在来源 rank，即使该 rank 没有被选中的专家。
- 目标节点是远端节点：取该 token 在该节点中**第一个出现的目标 rank**。
- 每个 token 单独决定；不是一个 batch 共用一个 primary。

记录中保存来源 rank、来源 token 编号、primary，以及 top-k 的目标 rank、专家和权重。rank 9 因此能在接收后判断哪些贡献属于自己、哪些需要转给 rank 10；不需要 rank 9 CPU 另行获取一张逐 token 转发表。

先打包本地记录并生成计数，再由 CCU 交换计数。AIV 根据计数计算 send/recv 段偏移、检查容量，随后发布基础路径命令。CCU 将首副本写入 rank 9 的接收 HBM。

这个阶段不搜索机内多路径。**跨机 payload 仍是 CCU 传输**，不是原生 HCCL AllToAllV；只是路径使用注册好的基础跨机通道。

### 4.3 阶段二：节点内 fanout，然后做通信 planning

rank 9 的 AIV 从首副本中读到目标 rank 9、10：

1. 每个不同的目标 rank 生成一份 fanout 记录。
2. 如果 rank 10 上有两个被选中的专家，先给 rank 10 发一份 token 数据，再在 rank 10 展开成两条专家输入。
3. 生成本阶段的 rank→rank 计数，CCU 汇集这些计数。
4. AIV 此时才运行多路径 planner，决定 `9→10` 的字节如何分流。
5. CCU 完成分发后，目标 rank 的 AIV 生成本地专家输入和反向映射；接入层调用原生专家布局算子排序。

这里的 PackExpand / fanout 是“从每目标节点一份，展开成每目标 rank 一份”。它不是专家 GEMM，也不是 Host 再次下发的独立规划任务。

### 4.4 哪些数据被去重，哪些不能去掉

去重省的是重复的**传输 payload**，不能丢失 top-k 专家槽和各自权重。例如 rank 10 上两个专家都被选中，两个专家计算和两个加权贡献仍必须保留。

对某个 token，若六个专家分布在三个远端节点，阶段一最多需要三个对应节点的首副本；不是无论路由如何都只发一份。

## 5. 多机 Combine：与 Dispatch 相反，但规划位置不同

专家输出已经产生后，Combine 的目标是回到来源 token：

![多机 Combine：三个 rank 内的 Host、AIV、CCU 及编号执行步骤](diagrams/combine-rank-flow.svg)

| 步骤 | 参与者与执行位置 | 对这个 token 做什么 |
| --- | --- | --- |
| ① | 所有 rank 的 Host → 本卡 Device | 专家输出可用后，各 Host 分别提交本卡 CCU Combine 和融合 AIV Combine。来源 rank 0 也要启动，负责接收并恢复最终 token。 |
| ② | rank 9 / 10 AIV；所有 rank 的 CCU 参与控制协议 | AIV 使用本次 Dispatch 的反向映射，对本卡同一 token 的专家贡献加权归并。默认复用 Dispatch 第二阶段计数的转置，CCU 仍交换本轮需要的控制信息。 |
| ③ | 每个 rank 的 AIV block 0 → 本卡 CCU | 对本节点汇集流量做多路径 planning，发布本 rank 的 XN 命令并置 gate。本例实际发出 `10→9` 分流命令的是 rank 10 AIV。 |
| ④ | rank 10 CCU → rank 9 CCU / 接收 HBM | 使用 direct + alternate 将 rank 10 的本卡归并结果发给 primary rank 9；完成后通过 Done 通知 AIV。 |
| ⑤ | rank 9 AIV | 将本卡贡献与 rank 10 等同节点 rank 的贡献归并，形成这个 token 在节点 B 的一份节点结果。 |
| ⑥ | 所有 rank 的 AIV → 本卡 CCU | 默认复用 Dispatch 第一阶段计数的转置，计算返回偏移并发布 payload 命令；仍有地址 / 错误 / 完成握手，但不再做机内多路径搜索。 |
| ⑦ | rank 9 CCU → rank 0 CCU / 接收 HBM | 基础跨机通道返回一份节点结果，完成后更新 Done。 |
| ⑧ | rank 0 AIV | 汇总各目标节点返回的结果，按来源 token 顺序生成最终 BF16 输出。 |

这张图中的编号从 Combine 的第 ① 步重新开始。所有 rank 都执行本次 Combine；图中向左的青色箭头表示示例 token 的返回方向。**Dispatch 的多路径规划在跨机接收之后，Combine 的多路径规划在跨机返回之前。** 两者均由 AIV 在 Device 内推进，不需要中途让 Host 收回计划再下发。

具体到 rank 9、10：

- rank 10 先将自己持有的同一 token 的多个专家贡献加权归并，发送给该 token 的 primary rank 9。
- rank 9 将自己的贡献和 rank 10 等同节点 rank 的贡献归并。
- 节点 B 对来源 token 的节点级结果只向 rank 0 返回一份。
- rank 0 汇总各目标节点的结果，恢复来源 token 顺序。

**多路径发生在 Combine 阶段一 `10→9`，不是跨机返回阶段二 `9→0`。** primary 已由 Dispatch 记录，Combine 不重新挑一个 primary。

默认使用 Dispatch 的计数缓存和反向映射：阶段一计数使用 Dispatch 阶段二矩阵的转置，阶段二使用 Dispatch 阶段一矩阵的转置。缓存受本次 Dispatch epoch 约束，不能拿上一批 token 的映射套下一批。

反向映射记录“接收记录 → 专家槽”“fanout 记录 → 首副本”“首副本 → 来源 token”的关系，避免 Combine 再从头扫描并分组。多核分别处理自己的描述符和数据区；少量前缀汇总及 planner 仍由本 rank 的 block 0 执行。

加权与累加使用既有数值约定：向量内使用 FP32 累加，必要的节点级 wire 结果写为 BF16。分层归并的舍入点与扁平原生归并可能不同，因此使用明确误差界验证，不能宣称所有输入逐 bit 相同。模型适配还将权重先转为 BF16，再供分层计算，以匹配原生 weighted-unpermute 的权重精度。

## 6. Planner 究竟放在哪里，能看见什么

### 6.1 每个 rank 都有 planner；不是每个 AIV block 都独立选路

当前不是“整机 rank 0 收齐流量并广播计划”，而是：

```text
相同阶段计数 + 相同静态候选目录 + 相同预算
                  ↓
本节点每个 rank 的 AIV block 0 计算相同的节点资源分配
                  ↓
各 rank 只把属于自己发送行的命令写入自己的 XN
                  ↓
各自的 CCU 执行自己的发送任务
```

以节点 B 的 rank 8–15 为例，各 rank 都能重建本节点 `8×8` 的流量问题。rank 9 计算计划时不是只看 `9→*`，还会考虑 rank 8、10 等对共享资源的占用；最终只发布自己的发送行。

选择重复计算这个小问题，是为了省掉 leader 选举、专门的计划广播和新增同步。代价是每张卡都做一次小规模规划。**不需要 rank 0 CPU 和 rank 9 CPU 在每次调用中先通信协商计划。** 初始化配置通信是另一回事。

### 6.2 “实时流量”是当前调用的计数，不是硬件全机流量仪表

规划粒度是一次调用的当前通信阶段：先把本 rank 的 token 记录按 peer 聚合，再用矩阵计算每条流的分流量，不是给每个 token 单独运行一次求解器。各 rank 本次的 token 数可以不同，也可以为零；这里的 batch 指本次算子输入窗口，不要求全模型的所有请求同时到齐。

planner 的输入是：

- 当前阶段计数矩阵：`M[s,d]`，表示发送记录数。
- 当前阶段每记录的 wire 字节数；Dispatch 与 Combine dtype 可以不同。
- 合法候选路径及资源共享关系。
- 调用方显式提供的同时间窗 TX/RX 背景字节预算（如果有）。

分层内核通过 CCU 把各 rank 的计数行写入对端矩阵区，因此各 rank 获得全 EP 的矩阵。单机原生布局模式则使用原生统计 AllGather 的结果。AIV 从自己的设备内存读取矩阵，不是在直接读取其他机器的普通内存。

计数单位是当前阶段的 wire 记录，不一定等于 token 数：阶段一是目标节点首副本数，fanout 是目标 rank 记录数，单机原生布局通常是专家展开记录数。scale 与对应数据使用相同记录数、不同字节宽度。因此不能把某份专家记录矩阵直接当成分层首副本矩阵。

这里的“全局目标”是**一个物理节点内的全部相关资源**，不是优化整个 EP 的所有物理链路。全 EP 矩阵是信息来源，机内最大负载是优化目标，二者要区分。

当前实现不会自动读取其他模型、其他进程或其他通信任务的所有硬件队列/端口流量。背景预算不传时，不能假装这部分负载已被精确建模。新 vLLM 接入目前未接入外部实时流量采样服务。

### 6.3 direct、L1、helper 的资源模型

- direct：机内基础有向边 `s→d`。
- L1 alternate（kind=2）：经过可用的 L1 通道，计入源 rank 的共享 L1 TX 和目标 rank 的共享 L1 RX。
- helper alternate（kind=1）：经过注册好的 helper 转发候选，模型计入 `s→helper` 和 `helper→d` 两段资源。
- 跨节点基础流量：路径不由本机 planner 改写，但在本阶段矩阵中存在的跨节点字节及显式背景预算，会占用本机对应 TX/RX。

多个 peer channel 指向同一聚合端点组（现场常称 pgeid）时，不能把它们当成多份独立带宽。当前目录并没有提供“任意选择聚合组中第几根物理成员口”的能力。容量默认使用归一化值 1000；不是测得的 GB/s。

### 6.4 分流比例如何动态决定

设某条流总量为 `B[s,d]`，分给 alternate 的字节数为 `x[s,d]`，则 direct 保留 `B-x`。当前每条流最多选择一个 alternate，与 direct 组成两路；不是同时使用任意多个 helper。

纯 L1 情况的直观目标是尽量降低：

```text
所有本地 direct 边剩余负载
所有本地 L1 TX 的固定负载 + 分流发送量
所有本地 L1 RX 的固定负载 + 分流接收量
这三类资源中，按容量归一化之后的最大值
```

注水方法选择一个水位 T：大流在 direct 上保留到 T，把超出的部分移到 L1，同时检查 L1 TX/RX 是否装得下。水位不是固定的 1/8、1/2 或 2:1 比例；各流最终比例可以不同。

当前比较三个完整候选：全 direct、固定半分候选、动态候选。只有模型峰值严格改善才接受对应 alternate；否则保留 direct。分流字节按实现要求对齐，允许分界在一个记录内部，因为两段写到最终接收缓冲区的连续、不重叠位置。

路径选择和字节分流不是复制数据：若一条流共 1 MiB，direct 发前 640 KiB、alternate 发后 384 KiB，接收端仍得到 1 MiB，而不是两份 1 MiB。

### 6.5 快速路径与一般图

- 每节点最多 8 个 rank、独立 direct 边、共享 L1 TX/RX、容量一致且数值可表示：使用 `register_waterfill32`，在 AIV 寄存器/UB 中处理小问题。
- 32 位范围不适合时，可以退到 64 位 compact 算法。
- 存在 helper、非均匀容量或不满足快速拓扑/字节对齐等条件：使用参考规划器。原生 scale 的 160 字节行可能使部分流不满足 compact 的 64 字节整倍数条件，此时回退是合法行为。
- 一般 helper 图使用有界启发式搜索，不保证找到数学上的全局最优；搜索失败不能证明没有更好的路由。

`model_peak_before/after` 是模型归一化负载分数，不是微秒。模型峰值下降也不保证端到端下降：规划、发布、握手、本地处理、真实硬件共享关系都可能影响净收益。

## 7. AIV 与 CCU 如何配合：一轮交换的具体时序

### 7.1 XN 放命令，CKE 通知“可以读”，Done 确认“已经完成”

AIV 不把 planner 函数发给 CCU。函数随 AIV kernel 编译，执行时读本批计数，产生小型命令：

| 控制内容 | 用途 |
| --- | --- |
| 每 peer 的 source / receive 地址 | 本地发送段及本地接收段位置 |
| directBytes / relayBytes | 两条路径分别搬多少字节 |
| pathIndex | 从初始化目录中选哪条 alternate |
| Epoch / Done | 当前命令序号及完成序号，避免读到上一轮完成值 |
| ErrorStatus | 容量、路由、记录等错误 |
| SelfChunks / SelfGo | 本地 self-copy 的执行参数 |

这些命令通过已映射 XN 写入，**当前不是 `AIV → 普通 HBM CommandBlock → CCU 轮询` 的实验方案**。计数和 payload 存在 HBM，不代表命令邮箱也采用普通 HBM CommandBlock。

### 7.2 有计数交换的阶段

```mermaid
sequenceDiagram
    participant H as 本 rank Host
    participant V as 本 rank AIV block 0
    participant C as 本 rank CCU
    participant P as 对端 CCU
    H->>C: 提交已注册程序
    H->>V: 提交融合 AIV kernel
    V->>V: 准备计数行/控制行并完成可见性操作
    V->>C: 写 Epoch；置 CKE gate
    C->>P: ready 握手；交换计数/控制数据
    P-->>C: 接收和发送完成通知
    C-->>V: 写 Done = 本次 Epoch
    V->>V: 读矩阵，算偏移；在指定阶段执行 planner
    V->>C: 写所有 peer 的 XN 命令；发布下一 Epoch/gate
    C->>P: 交换接收地址与错误状态
    C->>P: 发起 direct 和 alternate writes
    C->>C: self-copy 与已发起的远端传输重叠
    P-->>C: 双向 payload 完成握手
    C-->>V: 写 Done = 下一 Epoch
    V->>V: 继续 fanout / 归并，或结束本算子
```

其中 CCU 的循环包含很多 peer，但不会让 Host 对每个 peer 再 launch 三次。各 peer 的 payload writes 先批量发起，再等待相应完成。

AIV 和 CCU 运行在不同执行流上。AIV 在调用者 stream，CCU 使用关联的通信 stream；不能靠 `sleep` 或“都在同一 stream”代替上述协议。AIV kernel 返回前等待自己的最后一轮通信完成。

### 7.3 为什么要 flush / fence，为什么还要 peer 握手

AIV 写完数据或 XN，不能仅凭源码顺序就假设 CCU 已观察到。当前 `WriteSlot/Signal/Await` 使用既有缓存维护、屏障和有序读写序列，确保 payload、控制变量和 gate 的发布顺序。

本地 gate 只说明**本 rank**准备好了，不能证明对端接收地址和容量也准备好了。因此 CCU 仍需要 peer 地址/错误握手。

peer 通知使用四个槽：ready、metadata、address+error、payload。地址和错误使用同一个通知槽的不同 bit，等到 mask=3 才继续。不能把同一 bit 连续置两次当成一个可累计的计数器。

写 Done 之前，CCU 不仅等待自己的发送操作，还等待各 peer 的 payload 完成通知。这样才允许后续阶段复用缓冲区、变量与通知槽。即使某 rank 本地 token 数为零，也不能退出集体协议。

### 7.4 为什么不让 AIV 在运行时获取 EID

EID 查询、拓扑校验和通道注册是 Host 初始化工作。AIV 只选择已注册目录的 `pathIndex`，CCU 根据该索引使用对应通道；helper 不需要在本轮额外申请一条连接。

因此动态的是**当前流量对应的路径选择和分流量**，不是临时创建任意新端点。合法 helper 集合由目录决定；目录未提供的 helper 不能凭 rank 编号自动启用。

## 8. 到底启动几次、握手几次

必须分别数“Host kernel 启动”“device 内阶段”“本地 gate/Done”“peer 通知”。它们不是同一个指标。

### 8.1 分层内核（多机主要路径）

| 方向/阶段 | 做什么 | 多路径搜索 | metadata 模式 | 本地 gate/Done 次数 |
| --- | --- | --- | --- | --- |
| DispatchPrimary | 首副本跨节点/本组留源 | 否 | FullCounts | 2 |
| DispatchExpand | 节点内 fanout | 是 | FullCounts | 2 |
| CombinePrimary | 节点内汇集到 primary | 是 | ControlOnly，复用转置计数 | 2 |
| CombineReturn | 节点结果返回来源 | 否 | PayloadOnly，复用转置计数 | 1 |

默认一对 Dispatch+Combine 消耗 7 个递增 epoch；关闭 Combine 计数复用时变为 8 个。表中不是“与所有 peer 总共只交互 7 次”：每阶段内部还存在各 peer 的地址、错误、完成通知。

核心 C API 每方向是 **1 个聚合 CCU 启动 + 1 个融合 AIV 启动**，不随 peer 数变成 193 次 Host 下发。但模型适配之外的量化、专家排序等原生算子另计，不能把整个模型 Dispatch 边界都说成只有两次启动。

保留的 `HEP_SINGLE_GROUP=1` 是旧自定义数据处理路径的可选单组特化：每方向一个通信阶段，默认计数复用下一对消耗 4 个 epoch。它不是新单机“原生处理 + raw CCU”的入口，多机不能套用此特化省掉跨机层次。

### 8.2 新单机原生布局接入

```mermaid
flowchart TD
    I["模型 BF16 token + top-k + 权重"] --> S["原生统计: expert counts 与 HCCL AllGather"]
    S --> M["把已聚合 expert counts 合成 rank 流量矩阵"]
    M --> P["原生 token 排列及按配置量化"]
    P --> T["每份 payload/scale: 本地 D2D 入注册区 + CCU + AIV planner + D2D 出注册区"]
    T --> E["原生专家布局; 专家 GEMM 在算子计时外"]
    E --> U["原生逆专家排列"]
    U --> B["CCU 返回: 使用 Dispatch 矩阵的转置"]
    B --> W["原生加权逆排列; 输出 BF16"]
```

原生统计的 HCCL AllGather 与 CCU 不冲突：前者提供数量，后者传 payload。新 raw profile 使用 known-counts 模式，不再把相同矩阵交换一遍。

每份 raw 数据传输调用 `hep_transport`，一次 CCU 启动、一次 AIV 启动、一次 payload gate/Done；地址/错误及 payload 完成握手仍保留。

- BF16：Dispatch 一个数据传输，Combine 一个返回传输；一对 2 次 raw 调用、2 个 epoch。
- MXFP8：Dispatch 按原生顺序分别传 scale 和数据，Combine 传 BF16 结果；一对 3 次 raw 调用、3 个 epoch。
- raw 的 AIV 只做计数校验、偏移、planner 与命令发布，不再执行自定义的 token pack/专家归并。

这不表示原生统计、量化、排列都消失了。它们仍是完整算子开销，只是与 native baseline 复用同一实现。raw 接口为每次数据/scale 传输独立计算当前字节计划；目前没有把 scale 和数据的两个提交合并，也没有复用它们的动态分流比例。

接入采用同调用者 stream 的有序提交；外部 C API 与 torch_npu Host task queue 的顺序需要明确保证。当前要求进程启动前 `TASK_QUEUE_ENABLE=0`，或使用有额外同步成本的诊断模式。不能将二者的性能差当作多路径收益。

## 9. “去重时 %6 选专家槽”到底是什么意思

### 9.1 先区分历史讨论与当前代码

**当前代码没有 `token_id % 6` 的 primary 轮转。** 当前多机规则是第 4 节所述的“逐 token、逐目标节点选第一个目标 rank；本节点 primary 留来源 rank”。新单机原生布局路径也没有这个 primary 选择步骤。

此前讨论的 `%6` 应理解为一种低成本的 **primary 分散策略设想**，不是 top-k 专家选择算法，也不是 CCU 的分流比例。不能将它写成当前实现已经生效的均衡机制。

若采用这个设想，合理的定义是对每个 token 使用 `token_index % top_k` 作为扫描专家槽的起点，再循环寻找属于目标节点的有效目标。top-k=6 才写作 `%6`；算法不应硬编码 6。

```text
仅用于解释历史设想，非当前代码：
for 每个 token t:
    start = token_index(t) % top_k
    for 每个被选中的目标节点 N:
        从 start 开始循环扫描该 token 的专家槽
        找到第一个位于 N 的目标 rank，作为该 token 对 N 的 primary
```

不能直接拿全局 `%6` 对应的 rank 作为所有目标节点的 primary，因为那个专家可能根本不在当前目标节点。

**粒度是逐 token，而不是逐 batch。** 按 batch 只选一个起点/primary，会让一个大 batch 的大量 token 同时集中到一张首收卡，达不到原先分散入口工作的目的。可以给逐 token 索引加来源 rank/call 的确定性偏移，减少多个来源使用相同起点的相关性，但这仍是额外策略，不是当前行为。

### 9.2 为什么异步发送不自动消除均衡需求

异步解决的是“Host 不必等前一个发送完成才能提交下一个”；它不会改变每条流必须经过的端口、接收 HBM、primary 的 fanout 工作量或归并工作量。

例如 6,000 个 token 都在节点 B 同时选择 rank 9 和 rank 10：

- 若 primary 总是 rank 9，即使所有发送都异步入队，仍有 6,000 份首副本进入 rank 9，后续 fanout 和反向节点归并也集中在那里。
- 若有可用且近似独立的资源，将首收/归并职责分散到 rank 9、10，可能降低单卡入口或处理队列的峰值。
- 若两张卡共享同一个真正瓶颈，或者发送本来就很稀疏、没有排队，分散 primary 不一定带来收益，还可能增加不必要的本地转交。

因此原先设计初衷是**分散 primary 的累计入口与处理负载**，而不是解决“发送 API 是否同步”的问题。异步是时间调度属性，primary 分配是工作归属与资源负载属性，两者不能互相替代。

而且当前传输是先把一批 token 按 peer 打包，再发连续字节段；不是为每个 token 单独创建一条网络发送任务。“每个 token 已经完全独立异步发送”并不符合当前实现。

### 9.3 为什么简单 %6 不是均衡保证

六个槽可能映射到同一个 rank，或多个槽重复映射到某个 rank。按槽轮转不能保证按 rank、按节点或按字节均衡；token 路由变化、候选 rank 数变化、共享端口和本地工作量也会改变效果。

若未来重新引入 primary 均衡，应先明确候选集合、按什么成本均衡、是否允许非专家卡做 primary、增加多少 fanout/归并流量，并把选择写入 Header/反向映射，保证 Combine 原路归并。不能只加 `%6` 就声称全局最优。

当前通信 planner 优化的是**primary 已确定后**的字节路径。primary 分散与 direct/alternate 分流是两个层次的优化；当前没有让 planner 联合搜索二者。

## 10. 已有重叠与仍然存在的阶段边界

当前确实存在的重叠包括：

- CCU 批量发起不同 peer 的 direct/alternate writes 后再等待。
- CCU 本地 self-copy 与此前发起的远端通信重叠。
- 自定义分层数据路径使用 MTE 批量搬运和向量归并，UB 双缓冲在数据处理内部重叠加载、计算、写回。
- indexed 路由描述符按 token/记录分工，多核准备；少量前缀和控制由 block 0 完成。

当前不能据此宣称：

- 一个 tile 刚打包好就立刻启动该 tile 的 CCU，而后续 tile 同时继续打包；现实现仍按完整阶段准备后发布。
- 一个专家输入刚到就立即与其他 token 通信重叠执行专家 GEMM。
- planner、payload 发布与通信全都没有暴露成本。
- 新单机入口零拷贝；它目前明确有注册 arena 的 D2D staging。
- 多机适配完全无 Host 同步；当前为了动态专家行数和错误检查仍保留同步，这些成本必须计入完整 Dispatch/Combine。

减少 launch、加快 planner、加快数据处理、增加通信重叠，是不同优化。两次 kernel 启动不等于两阶段之间没有屏障，也不等于所有通信延迟都被掩盖。

## 11. 如何解释结果，避免把不同收益混在一起

| 对比 | 能回答的问题 | 不能直接推出 |
| --- | --- | --- |
| 同一通信微基准 direct vs multipath | 在同一矩阵、wire 宽度、CCU 协议下，多路径的净通信模块收益 | 完整 MoE 或模型同百分比加速 |
| 同一完整接入 direct vs multipath | 包含原生处理、统计、staging 后，多路径有多少净收益 | CCU 必然比原生通信更快 |
| 完整接入 multipath vs native | 同一路由、dtype、数值约定和计时边界下，接入是否有算子级优势 | 模型吞吐必然按该比例提高 |
| 实际模型 native vs CCU 后端 | 模型预填充延迟/吞吐和输出正确性 | 已覆盖所有拓扑与负载 |

native 应保留实际 AllToAllV/MC2 选择策略并记录选择结果；不能为了赢基线而强制它走不合适的算法。direct 和 multipath 则使用同一套 CCU 接入，仅改变路由策略。

判断 planner 是否有效，同时看：模型峰值、实际 alternate 字节、发布后的路径，以及未插桩的时延。`alternate=0` 可能是合理拒绝，不必然是 bug。按本 rank 记录的分流字节可以汇总；同节点重复计算得到的 `model_peak` 不能按 8 张卡再相加。

`exchange` / `payload_wait` 包含控制、对端就绪、地址握手、self-copy 和真实传输，不能全部称作链路带宽时间。其他 rank 等待准备较慢的 rank，也会被记入这段。设备 ticks 未取得频率前，不能当成纳秒直接与 Host 微秒相减。

## 12. 从哪里读代码

以下按阅读顺序排列；函数名比历史文档的行号更稳定。

| 问题 | 入口 |
| --- | --- |
| Host 如何注册、下发 CCU/AIV | [runtime.cc](runtime.cc)：`hep_create_v2`、`Register`、`TransferBatchBody`、`hep_dispatch_v2`、`hep_combine` |
| Device 两个方向的阶段顺序 | [device.cpp](device.cpp)：`DispatchKernel`、`CombineKernel` |
| AIV 如何规划、发布和等完成 | [device.cpp](device.cpp)：`Exchange`、`WriteSlot`、`Signal`、`Await` |
| primary、fanout、专家展开及反向映射 | [indexed_plan.h](indexed_plan.h)：`PrimaryFor`、`CountPrimary`、`EmitFanout`、`EmitExperts`、`BeginReverse` |
| 哪个阶段需要多路径，通用资源模型 | [core.h](core.h)：`NeedsMultipath`、`TransportCommand`、`ResourcePeak`、`PlanRoutes` |
| compact 与 reference 的选择 | [fast_plan.h](fast_plan.h)：`PlanConfigured`；[fast_plan_topology.h](fast_plan_topology.h)：`BuildFastTopology` |
| 寄存器注水实现 | [fast_plan32.h](fast_plan32.h)：`RegisterPortLevel`、`CompactL1Plan32` |
| 向量搬运和归并 | [payload_pipeline.h](payload_pipeline.h)、[payload_schedule.h](payload_schedule.h) |
| CCU 本地拷贝与远端重叠 | [ccu_self_copy.h](ccu_self_copy.h)、`TransferBatchBody` |
| 原生布局 raw 传输 | `runtime.cc::hep_transport`、`device.cpp::TransportKernel`、[transport_plan.h](transport_plan.h) |
| 完整真实路由对照 | [benchmark_moe_replay.py](benchmark_moe_replay.py)、[integrated_replay_adapter.py](integrated_replay_adapter.py) |
| 模型侧如何切换 native / CCU | [vLLM 接入文档](https://github.com/COLDTEA-L/vllm-ascend-v41-private/blob/40e136b1bac8c635c0466a8e1c0817ca35004b68/docs/features/ccu_prefill_moe.md)，以及该提交的 `ccu_dispatcher.py`、`ccu_transport.py`、`moe_comm_method.py` |

给首次听讲者的推荐顺序：先看第 1–2 节明确边界，用第 4–5 节走完 rank 0/9/10 的例子，再用第 6–8 节解释 planner 与 AIV/CCU 协议，最后用第 9 节回答 `%6` 与异步均衡的疑问。
