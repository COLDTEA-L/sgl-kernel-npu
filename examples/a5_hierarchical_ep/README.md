# AIV planning + CCU 多节点 MoE EP：实现与上机验证

本目录是独立可编译的 Dispatch / Combine 正确性实现。EP 大小来自通信域 `WORLD_SIZE`，没有固定为 8 或 32；目标配置是 4 节点 × 8 卡的 EP32，单机 EP8 使用同一份内核和运行时。

**当前证据：本地无卡 CANN 9.2 编译、库加载及 CPU 数值回归通过。用户提供的 DeepSeek 现场报告显示 `36f111c` 在 CANN 9.3.0 编译通过，双卡 FP32 六轮通信通过；EP8 尚未通过，真实 EP32 尚待验证。本文新增的混合 die 配置修正仍需上卡复测。** 运行本文的检查后再报告对应层级的通过结果。

## 1. 实现范围和接口

| 文件 | 职责 |
|---|---|
| `core.h` | CPU/AIV 共用的去重、展开、加权归并、资源负载和路径选择 |
| `device.cpp` | AIV pack/plan/finish；发布 XN、触发 CKE、等待 CCU completion |
| `runtime.cc` / `api.h` | 通信域、拓扑与 EID 绑定、CCU 注册/启动、C ABI |
| `hierarchical_ep.py` | PyTorch NPU 正确性适配器 |
| `test_core.cc` | 不依赖 NPU 的全流程数值及 planner 回归 |
| `test_distributed.py` / `run_ep8.sh` | 多卡正确性、复用、热点、零接收、错误传播测试 |
| `prepare_manifest.py` / `merge_manifests.py` | 发现并验证本机 helper 候选、合并多节点目录 |

输入：每 rank 的 `hidden[T,H]`（Dispatch 支持 FP32/BF16/MXFP8 E4M3FN，Combine 独立支持 FP32/BF16），以及 `expert_ranks[T,K]` int32、`expert_ids[T,K]` int32、`weights[T,K]` FP32。router 的 top-k 结果由模型提供；算子根据这些 device Tensor 计算实际通信计划。专家 ID 是目标 rank 内的非负编号。

混合 dtype 的源码依据、scale 布局、调用示例和 EP8/EP32 测试见 [DTYPES.md](DTYPES.md)。MXFP8 输入可以在 Python 入口用官方 device 算子量化，或直接传入已量化 payload 与 E8M0 scale；`dispatch_with_scales()` 额外返回专家行对应的 scale。

Dispatch 返回固定容量 `expert_input[capacity,H]`、`expert_ids[capacity]` 和 device `valid_count[1]`。前 `valid_count` 行有效，顺序由算子定义，未按 expert 排序；模型接入时需要专家计算层支持这种行布局，或自行分组并恢复顺序。Combine 消费相同顺序的专家输出，对保存的原 token 映射加权归并，返回 `[T,H]`。

当前约束：

- 连续 Tensor、所有 rank 的 T/H/K/capacity 相同、T/H/K 为正数；支持 rank 收发数为零，不支持整批 `T=0` 或 `-1` 表示无效专家。重复 rank / 重复 expert 保留各 top-k 槽位语义。
- 同一 handle 绑定一条 caller stream；必须 Dispatch→专家计算→Combine，再复用。没有跨 batch 并发、自动求导或 graph capture 支持承诺。
- 默认 capacity=`world*T*K` 是保守正确性容量；大形状会非常占 HBM。C API 可设置较小的共同容量，溢出报错，不静默丢 token。
- AIV 路由与归并目前使用标量循环；通信按 round-robin 配对依次完成；每阶段收集全局计数矩阵，各 rank 的 AIV 确定性地重复计算同一计划。这是正确性基线，尚不是吞吐优化版，也没有接入现有 DeepEP wheel / SGLang 调用路径。
- C API 异步下发。Python 适配器在进入外部 C API 前同步生产者 stream，以处理 torch_npu 的 host task queue，因此 Python 示例不能证明“整个调用无 CPU 同步”，也不能用于性能结论。动态路由和路径选择始终由 AIV 完成，Python 不下载 counts 再规划。
- `dies[r]` 是 rank r 所在设备的**本地** IO die 编号，不是全机共享编号；允许不同 rank 分别使用 0 和 1。同一 rank 的通道、XN、CKE、CCU kernel 当前仍须使用同一个本地 die。Python 调用方通过 `dies=[...]` 配置；省略时保持全 0 的兼容默认，不会自动探测。

## 2. 从 host 下发到 device 的完整流程

### 初始化一次

1. 每个进程选择本地 NPU，创建数据和元数据两个 HCCL 通信域。Python 示例用 Gloo 广播 root info；这只是启动配置交换。
2. host 校验各 rank 的配置一致性，分别保留 `groups`（逻辑去重/归并组）和 `nodes`（真实物理节点）。同一逻辑组不得跨物理节点。
3. 查询 rank graph。物理同节点基础路径取 layer 0，跨节点基础路径取 layer 1；当前仅支持 UB_CTP。没有匹配 IO die 的路径就报错，不回退到假跨机或 HBM relay。
4. 对本节点的 helper 候选，读取当前机器验证生成的 EID manifest；通道逻辑对端仍是最终接收 rank。可选启用 rank graph 的同节点 L1 路径。核对双向目录、EID 和 IO die。
5. 分配 payload / 元数据工作区和内存 token；申请映射 XN 与 CKE；每个 peer 独立执行 `RegisterStart → Register → RegisterEnd` 注册固定 CCU kernel，要求动态 task args 数为 0。全部注册后核对所有 kernel handle 和预约资源映射。XN 初值清零，初始化完成后才接受算子调用。

### Dispatch：源 rank 0 的 token 同时命中 rank 9、10

EP32 中 `groups[r]=nodes[r]=r//8`，9、10 同属组 1：

1. rank 0 的 AIV 遍历这个 token 的 top-k，对目标组去重。组内**第一个被选中的 expert rank**为 primary；若路由顺序中 9 在 10 前面，则 primary=9。每 token / 每目标组只打包一份 hidden，附带完整路由元数据。
2. AIV 写发送计数。元数据 HCCL AllGather 在 device buffer 间交换计数和 L1 背景量；host 仅下发固定调用，不读取 token 计划。
3. 各 rank AIV 计算收发偏移、资源负载与 direct/alternate 分片。固定 CCU kernel 在 route stream 上等待 CKE；AIV 写 XN 的地址、字节数、候选编号、epoch 后触发 CKE。
4. rank 0 的 CCU 与 rank 9 交换接收地址和 token，执行数据传输、双向完成握手，写 Done XN；AIV 等待 Done 后才进入下一步。
5. rank 9 的 AIV 解析到达记录，按组内目标 rank 去重并展开：保留发给 9 的一份，形成发给 10 的一份。再次交换计数，再次 AIV planning。此时可将 9→10 分成 direct 前缀和某条 helper / L1 路径的后缀。
6. 所有目标 rank 将收到的 hidden 展开到本地 expert 槽位，保存 `(source, token, slot, primary, expert, weight)` 映射，交给专家计算。

primary 按 token 的目标组决定，helper 按**当前阶段的 rank→rank 字节流**决定，不是按 top-k `%6` 或每 token 轮转。当前一个有向流最多选择一条 alternate，分流候选为约 1/4、1/2、3/4，按 64 字节对齐。拆分点可在记录内部，接收方等两部分完成后才解析记录。

### Combine：分别归并并返回

1. 各专家 rank 的 AIV 按保存映射，将本 rank 同一源 token 的多个 expert 输出加权求和。
2. 重新统计 Combine 第一阶段 counts、交换元数据、规划并发送至 Dispatch 保存的 primary。例如 10→9，可以使用与 Dispatch 不同的 helper。
3. primary=9 的 AIV 将同组各 rank 的部分和归并，再统计第二阶段 counts、规划并发送一份组内部分和至 rank 0。
4. rank 0 的 AIV 累加来自各目标组的部分和，得到最终结果。

Combine 并非直接转置 Dispatch 的流量矩阵，两个阶段都独立规划。C API 的 `already_weighted=1` 用于调用方已按槽位乘过权重的输出；默认由本算子乘权重。离线测试覆盖这两个语义；硬件脚本使用默认模式。

### “CCU 不落 HBM”的准确范围

helper 不接收应用层 payload Tensor，不执行 relay pack / forward kernel；CCU 直接向**最终目的**的接收地址执行 EID 路径 Write。源、最终目的和 primary 的工作区仍使用 HBM。rank 9 作为去重 primary 必须接收、解析并 fan-out，Combine primary 必须执行数值归并；这些 HBM 访问没有被消除。

控制链路是 **AIV→映射 XN→CKE→CCU→Done XN→AIV**，不是让 CCU 轮询普通 HBM CommandBlock。`choices` 和 routing metadata 可以在 HBM，AIV 将最终执行参数发布到 XN。

## 3. 负载模型及 EP 扩展

- 本阶段每条 L0 有向边一个资源；每个 rank 的 L1 TX、RX 各一个共享资源。
- 先计入所有基础流量，包括真正跨节点流量，再考虑同节点可选 L1 分流。L1 没有跨机基础流量时仍是合法可选资源，因此 EP8 不会把 L1 资源删掉。
- 调用方可传 device `int64[2]`，依次是本 rank 在同一估算时间窗中的 L1 TX / RX 背景字节数；必须非负。默认零表示没有注入外部背景量，**不表示已测得整机空闲**。目前没有自动读取硬件实时拥塞计数器。
- 资源带宽权重当前统一为 1000，属于等带宽近似；阶段间串行，因此未实现跨调用的在途 credit 预留。负载变化测试验证的是规划行为，不是硬件带宽最优性。
- EP32 / 64 / 128 共用 world 参数和配对调度，不使用固定长度 8/32 的表或 32-bit rank mask。矩阵与目录空间随 EP² 增长；每 rank 的通道/CCU kernel 资源随 peer 数增长。更大 EP 的资源上限、编译注册耗时和性能必须在对应硬件验证。

## 4. 拉取与编译

在已有仓库中：

```bash
git fetch origin
git switch feature/aiv-ccu-hierarchical-ep
git pull --ff-only
cd examples/a5_hierarchical_ep
source /usr/local/Ascend/cann-9.2.0/set_env.sh
bash build.sh 2>&1 | tee build.log
```

需要 A5 CANN 头文件、`bisheng`、g++、`pto/pto-inst.hpp`，以及支持 XN/CKE 预约映射的 hcomm 运行库。其他 CANN 版本需在目标机重新编译，不要只复制一个版本的二进制替换另一个版本的库。

`yuanwen_dsk` 现场使用 CANN 9.3.0 时，改为加载该容器实际 9.3.0 的 `set_env.sh` 并原地编译；9.2.0 不是强制版本门槛，不需要降级或复制 9.2 二进制。

成功标记依次为 `CPU_SUITE PASS`、`ABI_CHECK PASS`、`BUILD PASS`。产物为 `build/libhierarchical_ep.so` 和同目录的 `libhep_device.so`。只运行离线检查：`bash build.sh --cpu-only`。

当前无卡服务器的构建方式：

```bash
docker cp /home/liuyuanwen/sgl-kernel-npu/examples/a5_hierarchical_ep cam_lyw_92:/tmp/
docker exec cam_lyw_92 bash -lc 'source /usr/local/Ascend/cann-9.2.0/set_env.sh; cd /tmp/a5_hierarchical_ep; bash build.sh'
```

上机需安装匹配环境的 torch / torch_npu，八张卡对进程可见。用 `LOCAL_RANK` 选择设备；`--devices` 的物理卡顺序必须对应可见设备的本地 rank 顺序。HCCL、Gloo 的网卡、rootinfo 和驱动拓扑配置沿用该机器已验证的通信环境；没有设置任意猜测的网卡或 EID。

## 5. 先验证双卡与 EP8 基础协议

先核对 rank→物理卡→本地 die 映射。现场报告中，当前八卡顺序对应 `0,0,0,0,1,1,1,1`；这不是所有机器的固定规律。下文 EP8 命令使用该已报告映射，换机器或调整卡序后必须按实际情况修改：

```bash
export DIE_MAP=0,0,0,0,1,1,1,1
```

`--dies` 在通信测试中必须提供 **WORLD_SIZE 个按全局 rank 排列**的值，各进程传同一整份列表；不自动重复或截断。`--die 0|1` 仅适用于所有 rank 本地 die 相同的情况，与 `--dies` 互斥。默认仍为全 0。逻辑 group-size 不影响 die 映射。每 rank 会输出 `HEP_DIE_CONFIG`，后续 `HEP_CATALOG_VERIFIED`、`HEP_REGISTER_START` 的本地 die 应与之对应。

建议先双卡，隔离 XN/CKE 与跨 rank completion：

```bash
timeout --kill-after=10s 300s torchrun --standalone --nproc_per_node=2 test_distributed.py \
  --group-size 2 --ranks-per-node 8 --iterations 6 --dies 0,0
```

再执行 EP8 回归：

```bash
bash run_ep8.sh --dies "$DIE_MAP"
bash run_ep8_dtypes.sh --dies "$DIE_MAP"
```

双卡示例假定当前可见设备为物理卡 0、1。还应使用现场已验证的设备可见性配置选择物理卡 0、4，确认 LOCAL_RANK 0/1 确实映射到这两张卡后，以 `--dies 0,1` 复测双卡。不能仅在原来的物理卡 0、1 上改成 `--dies 0,1` 来冒充不同 die 端点测试；八卡完整测试仍不可省略。

该脚本依次跑四种逻辑分组，**物理节点始终只有一个**：

| 配置 | 验证内容 |
|---|---|
| EP8, group-size=1 | 每目标 rank 单独成组，去重协议退化为直接送目标 rank |
| EP8, group-size=8 | 真实单节点 EP8，组内 primary / fan-out / 归并 |
| EP8, group-size=4 | 逻辑 2×4，覆盖多目标组去重及多组 Combine 返回 |
| EP8, group-size=2 | 逻辑 4×2，扩大组间路由覆盖 |

默认每种模式六轮，循环覆盖：分散路由、所有专家集中 rank 0、所有专家留在本 rank。会产生重复 rank / expert 和零接收 rank，跨轮改变路由并复用 handle。每轮检查：

1. Dispatch 的实际有效 expert 行，与独立遍历所有源路由得到的 `(expert_id, hidden)` 多重集完全一致。
2. 专家计算用可核对公式 `y=x*(expert_id+1)+destination_rank*0.25`。
3. Combine 与独立加权/分层归并参考对比，FP32 容差 `rtol=atol=2e-5`。混合 dtype 测试同时检查 BF16 部分和舍入，见 DTYPES.md。
4. 每个 rank 的设备错误状态为 0，所有进程通过 barrier。

脚本还注入非法目标 rank 和容量不足，要求**所有 rank**收到明确错误，输出 `HEP_EXPECTED_ERROR_PASS`，不能挂住或静默截断。

整个脚本须退出 0 并打印 `EP8_SUITE_PASS`。逻辑 2×4/4×2 通过只能证明多组数据语义和协议分支；链路仍是单机 L0/L1，不能标记“真实 EP32 跨机通过”。

## 6. EP8 验证 direct + helper，无 helper HBM 中转

在测试机器上生成候选，而不是复制别的机器的 EID：

```bash
python3 prepare_manifest.py --devices 0,1,2,3,4,5,6,7 --dies "$DIE_MAP" \
  --output-dir logs/topology_ep8
```

工具读取当前机器 rootinfo、Atlas 拓扑和 live hccn；缺少数据时可指定 `--root-info`、`--topology-json`、`--hccn-tool`。输出 `peer_plan.tsv` 和包含来源证据的 `topology.json`。拓扑发现复用本仓库原实现 `430ff0b` 的 `a5_ccu_machine_topology.py`。无唯一、可验证的路径会排除或报错，不猜 EID。

这里 `--dies` 按 `--devices` 的顺序填写，每个物理设备一个值；direct 和 relay 分别校验源 die、目的 die，二者不必相等。`topology.json` 记录完整 `dies` 数组。现场旧 manifest 必须重新生成，不能只手工改 die 列或复制 EID。

```bash
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --dies "$DIE_MAP" --manifest logs/topology_ep8/peer_plan.tsv --require-multipath \
  --iterations 12 --tokens 8 --width 256
```

此命令未启用可选 L1，因此 alternate 流量必须来自 helper。日志需同时满足数值通过、`alternate_flows>0`，并在 `dispatch_plan` 中观察到 `kind=1`、非零 `alternate_bytes`、合法 helper rank。`kind=0` 是基础 L0，`kind=2` 是 L1，self 行的 path 信息不代表物理链路。

不同轮次的 helper 可能相同；要证明负载驱动的切换，需要构造能改变候选边拥塞的流量并对比路径日志，不能仅凭“启用了多个候选”宣称切换成功。离线 `BUDGET_PASS` 已包含一条 helper 变忙后改选另一 helper 的断言。

进一步用 `msprof` / 机器已有的链路计数工具检查：只在最终目的地址接收 payload，没有给 helper 分配中转 payload 工作区或调用中转 AIV kernel；按所选端口观察流量。软件结构可证明没有应用层 helper HBM 缓冲，硬件内部路径及带宽仍需要现场计数证据。

## 7. EP8 验证 L1 兼容性和背景预算

不提供 manifest 时可直接用 rank graph 的同节点 L1 候选：

```bash
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --dies "$DIE_MAP" --enable-l1 --require-multipath

timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --dies "$DIE_MAP" --enable-l1 --background-bytes 1073741824
```

第一条要求 alternate 确实产生流量；没有可用 L1 路径时不能当成多路径通过。第二条故意给每个 rank 的 TX/RX 增加很大的同窗背景量，应减少/关闭可选 L1，并保持数值正确；这里不加 `--require-multipath`。日志可对比 `kind=2` 的流量。**这只是注入预算，不会真实产生 1 GiB 背景网络流量。** 真正竞争实验需另行运行背景传输并校准测量窗。

helper 与 L1 同时启用：在第 6 节命令中追加 `--enable-l1`。默认每 peer 最多 8 条通道，可容纳 direct + 6 helpers + 1 L1；更多条目须调大 `--max-paths` 并验证 CCU 资源上限。

## 8. 有真实跨机环境后验证 EP32

四台 A5、每台八卡，安装相同版本并构建同一提交。全局 rank 按节点连续排列：0–7 / 8–15 / 16–23 / 24–31。四台都执行以下命令，分别设置 `NODE_RANK=0/1/2/3`，`MASTER_ADDR` 为节点 0 可达地址：

先按四台机器分别验证的本地映射，拼成同一份 32 项 `EP_DIES`。以下值**仅在四台均确认相同卡序及本地映射时适用**；不同节点可以有不同映射，逐段替换，各节点仍传完整且相同的 32 项列表。

```bash
export NODE_RANK=0
export MASTER_ADDR=填写节点0地址
export MASTER_PORT=29500
export EP_DIES=0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1
timeout --kill-after=15s 1200s torchrun \
  --nnodes=4 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  test_distributed.py --group-size 8 --ranks-per-node 8 --iterations 12 --dies "$EP_DIES"
```

**不要在单机上启动 32 个进程来冒充 EP32。不要把 EP8 的 `ranks-per-node` 改成 4 来伪造物理跨机路径。** EP8 逻辑分组只修改 `group-size`。

目标 MXFP8 Dispatch / BF16 Combine 配置请追加 `--dispatch-dtype mxfp8 --combine-dtype bf16`。先跑跨节点基础链路，不启用 alternate，要求所有 32 rank 数值正确和 `HEP_DISTRIBUTED_PASS world=32`。这一步会真实走 layer 1。若 rank graph 仅暴露 RDMA、没有符合配置的 UB_CTP layer-1 路径，当前后端会拒绝；不能把一般 RDMA 集群当成已支持的 A5 UB 拓扑。

再分别在四台机器生成各自八卡的 manifest，汇总文件后执行：

```bash
python3 merge_manifests.py node0.tsv node1.tsv node2.tsv node3.tsv --output ep32.tsv
```

输入顺序必须对应 NODE_RANK。各节点生成 manifest 时使用本节点的八项 `--dies`。合并工具只平移 local rank 编号，不更改端点 die、物理卡号或 EID；相同物理卡号在不同节点可重复。将同一份 `ep32.tsv` 放到四台相同路径，再给上述 torchrun 命令追加：

```text
--manifest /绝对路径/ep32.tsv --enable-l1 --require-multipath
```

本地 helper 候选来自各节点 manifest；跨节点基础通道仍来自全局 rank graph，不需要伪造跨节点 EID。核对 rank 0→目标节点 primary→该节点其他 rank 的 Dispatch，以及相反方向的两级 Combine；同时验证基础跨节点负载与可选 L1 共用预算。所有路径都必须完成数值、反复复用及错误状态检查。

## 9. 验证清单与故障定位

| 层级 | 必须完成的验证 | 当前状态 |
|---|---|---|
| 离线算法 | EP2/3/8/17/32/64/128；不同分组；独立数值 oracle；重复 expert；权重；溢出；L1 TX/RX；动态 helper | 通过 |
| 混合 dtype | EP8/EP32 六种组合、FP8/scale 字节保持、阶段复用、BF16 舍入 | 离线通过，NPU 待验证 |
| 编译 | AIV 真编译、CCU host 编译、链接、ABI 加载 | 本地 CANN 9.2 通过；现场报告 36f111c 在 9.3.0 通过 |
| 双卡 | 远端地址/token 握手，XN/CKE epoch 与零字节 round | 现场报告 36f111c 双卡 FP32 六轮通过；混合 die 待复测 |
| EP8 | 单组、2×4、4×2、singleton、热点、零接收、长循环、错误传播 | 待有卡验证 |
| EP8 alternate | helper 数据正确性、实际端口流量、无应用层中转 HBM；L1 和预算注入 | 待有卡验证 |
| 真 EP32 | 多节点发现、跨机地址/token、两级收发归并、拥塞、资源上限 | 待跨机验证 |
| 性能/集成 | 量化与 pack 融合、向量化 pack/归并、并行 CCU 调度、分片流水、模型集成、带宽/延迟 | 后续优化，当前不宣称完成 |

逐步扩大 `--tokens`、`--width`、`--topk` 和 `--iterations`，例如 100 轮，检查持续复用是否发生旧 epoch、通知复用、偏移越界或死锁；先用小 shape 完成正确性，避免默认最坏容量吃满 HBM。EP64/128 的离线通过不能代替相应规模的 CCU 资源验证。

日志关键点：`HEP_ARENA`→`HEP_CHANNEL_ACQUIRE`→`HEP_CREATE_PASS`→`HEP_ITER_PASS`→最终 PASS。设备状态 error：0 正常、1 非法路由、2 容量不足、3 非法记录、4 等待 CCU 超时。初始化失败或通信超时后终止本次所有 rank 并重新启动进程；不要在部分失败的通信域继续测试。发生 AIV 超时后不会继续覆盖尚未完成的 XN 计划。

排查时保留：完整 stdout/stderr、所用 git 提交、CANN/驱动版本、rank→节点/物理设备/IO die 映射、manifest 与 topology.json、各 rank 状态，以及 HCCL/device 日志。外层 timeout 是兜底，遇到 timeout 不算通过。已有用户改动的旧 AllToAll 算子无需替换；本实现全部位于独立目录，通过显式入口调用。


### CANN 9.3：链路存在但报 no supported UB_CTP base path

若 `GetLinks` 成功、本 rank 查询 `srcEndpointDesc` 的 die 成功，而查询 `dstEndpointDesc` 返回 `HCCL_E_NOT_FOUND`，不能据此判断链路不存在。此前代码将远端属性在本进程可查询作为选路前提，这是错误限制；旧 EP8 后端只强制检查本端 die，远端属性失败可以仅用于诊断。

修正后的初始化顺序：每个 rank 严格查询自身 graph endpoint 的 die，选择满足本 rank 配置的 L0/L1 路径；随后交换路径目录，要求 A 的 src EID 等于 B 的 dst EID、A 的 dst EID 等于 B 的 src EID；全部一致后输出 `HEP_CATALOG_VERIFIED`，再申请通道。远端 die 的保证来自对端完成的本地检查及双向端点绑定，不是仅信任 `dies[peer]` 配置。relay EID 仍使用经当前机器拓扑工具验证的 manifest。任何本端属性查询错误仍明确失败。

在 `yuanwen_dsk` 的实际 CANN 9.3 环境重新编译后，先复测双卡基础协议，再测混合 dtype 和 EP8。保持现场已验证的 CCU 调度环境；`HcclCommQueryCcuIns rc=7` 属于更早的初始化失败，不能仅凭该返回码区分调度配置与资源占用。卡被其他任务占用时应安排空闲窗口，不将未执行记为通过。

本次修正有本地代码对照和现场探针报告作为依据，构建服务器仍只有无卡 CANN 9.2 容器。`HEP_CATALOG_VERIFIED` 只表示目录校验通过，完整通信仍须到最终数值 PASS 才算通过。

### EP8：前四 rank 与后四 rank 的本地 die 不同

现场报告中 `--die 0` 无法覆盖 rank 4–7，而 `--die 1` 无法覆盖 rank 0–3。原因是旧测试入口广播单值 die，manifest 工具也要求两端 die 相同；这是配置入口的缺陷，不是“这台机器不能跑 EP8”。旧 EP8 后端在 `SelectRoute()` 从源端点读出本地 die，并在 `GetPeerPlanResources()` 检查同一个 rank 的路径 die 一致，然后按 `r.dieId` 选择线程、注册 CCU；它没有要求所有 rank 的 `r.dieId` 相等。当前 runtime 也按 `dies[rank]` 分配 XN、CKE、注册 kernel，并为 die 1 使用第二条 CCU 线程。

本次新增 `--dies` 并修正 manifest 两端独立过滤。按第 5 节传入已验证映射，再依次跑不同本地 die 的双卡、EP8 基础、dtype、helper、L1；不要通过删除本端 die 检查或双向 EID 检查绕过配置错误。`HEP_DIE_CONFIG` 只记录请求配置，`HEP_CATALOG_VERIFIED` 才表示端点检查通过；都不能代替数值 PASS。

后续现场已在 8/8 卡空闲时复现 `HcommCcuKernelRegister rc=7`，并通过拆分注册轮次的独立探针缩小原因，见下一节。其他位置的 rc=7 仍需按具体接口和现场日志定位，不能统一归因于卡占用。

### 注册：双卡通过，但四卡 / 八卡在第三个 peer kernel 返回 rc=7

用户提供的 CANN 9.3.0 独立探针结果：同一 `RegisterStart..End` 内第 3 次注册失败，逐 kernel 各自 Start/End 则连续 10 次成功；八个 rank、两种本地 die 均观察到相同现象。这支持采用逐 kernel 注册，但不构成所有 CANN 版本/所有 kernel 的“每轮上限为 2”规格，也不能用一个资源快照排除所有内部配额或分配器限制。

旧 EP8 的 `op_host/public_ccu.cc::RegisterKernel()` 每次封装完整的一组 Start/Register/End，`GetPeerPlanResources()` 将 peer 通道交给一个聚合 kernel；新后端则每 peer 一个 kernel，原先错误地将所有 peer 放进同一轮注册。因而 EP2 只注册 1 个，EP4 注册 3 个，EP8 注册 7 个，现场失败门槛与新代码完全对应。公开[注册调用顺序](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/commopdev/docs/en/api_ref/comm_opdev/control_plane_api/ccu_kernel_launch_execution/README.md)也采用 Start/Register/End 后再 Launch。

修正保持一次初始化，只将 Start/End 移到 peer 循环内；不在每个 batch 重新注册。显式预约的 XN/CKE 仍共用，peer kernel 按现有调度依次执行，AIV 等 Done 后才覆盖下一份参数。所有注册轮次结束后重新检查各 kernel 的 task args 数及共享 XN/CKE 映射地址；这个检查不代替真实执行。失败后终止本次全部 rank，不在失败实例上重试或强行追加 End。

在 `yuanwen_dsk` 加载实际 CANN 9.3.0 环境并重新编译，先用下述四卡测试跨过此前的第 3 个注册门槛（假设可见卡仍为物理卡 0–3）：

```bash
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=4 test_distributed.py \
  --group-size 4 --ranks-per-node 8 --dies 0,0,0,0 --iterations 6
```

再按第 5–7 节的八卡映射依次执行 EP8 基础、混合 dtype、helper 和 L1 测试。另增加基础协议长循环：

```bash
timeout --kill-after=10s 1200s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --ranks-per-node 8 --dies 0,0,0,0,1,1,1,1 --iterations 100
```

EP8 每个 rank 应出现 7 行不同 peer 的 `HEP_REGISTER_PEER_PASS`，再出现 `HEP_REGISTER_PASS kernels=7`（字段中还带 rank/die）与 `HEP_CREATE_PASS`。随后必须到数值 `HEP_DISTRIBUTED_PASS`：注册成功不能证明此前注册的 kernel 在后续 Start 之后仍可正确执行，也不能证明共享 XN/CKE 反复使用无误。若失败，保留 `HEP_REGISTER_PEER_FAILED` 中 rank/peer/die 与具体失败接口。

EP32 使用相同逐 kernel 注册逻辑，每 rank 需要 31 个 kernel；“10 个独立探针注册成功”不能代替 31 个真实 kernel、完整通道资源及跨机传输验证。
