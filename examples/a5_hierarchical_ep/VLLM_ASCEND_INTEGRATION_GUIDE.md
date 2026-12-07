# AIV + CCU 多路径 MoE：给 vLLM Ascend 团队的接入说明

**面向谁：**负责 DeepSeek v4.1 prefill MoE、通信后端和性能测试的开发者。本文说明为什么值得接入、替换哪一层、传什么数据、如何验证。它不是要求先拿到模型权重才能开始的部署手册。

**一句话方案：在 Ascend A5 上，用 AIV 根据当前 MoE 流量决定 direct / alternate 分流，再由 CCU 执行通信；单机复用原生数据处理，多机增加节点去重和节点归并。** 专家选择及专家 GEMM 保持模型语义，目标是减少 MoE 通信关键路径耗时，进而争取 prefill 收益。

**交付状态（2026-12-07）：**已有内核、vLLM Ascend opt-in 接入分支、CPU/编译检查与 NPU 验证脚本。历史通信微基准有正收益反馈；**这不等于本文接入版本已经通过真实模型验收，更不等于已有模型端到端加速结论。** 当前无法访问原实验机，不能把历史日志当成本次重新验证。建议接入团队先完成无权重的算子级验收，再在其可用模型环境验证。

## 1. 目标与交付边界

MoE 的路由流量随输入变化。单一路径可能繁忙，而同节点的其他合法路径仍有余量。本方案把一条 rank→rank 流拆成 direct 和一个 alternate 的不同字节区间，利用已有拓扑资源降低节点内最大负载。不是把同一 payload 复制发送两遍。

三个设计取向：

1. **把动态决策留在 Device。** AIV 读取当前阶段计数，计算分流比例和候选路径；不把每轮流量取回 CPU 再下发计划。
2. **把传输交给 CCU。** AIV 做数据处理与小规模规划，CCU 负责传输和 IO-die 转发；helper 转发不经过 helper 的应用层 HBM 收发缓冲区。
3. **尽量复用框架已有能力。** 单机保持原生 permutation、量化、专家排序与 weighted reduction，只替换通信边界，避免自写数据处理成本掩盖通信收益。

| 模式 | 数据处理 | 统计与通信 | 适用目的 |
| --- | --- | --- | --- |
| `native` | 原生 | 原生选择器决定 AllToAllV / MC2 等路径 | 原生基线 |
| `ccu_direct` | 与 CCU multipath 同一实现 | CCU 基础路径，关闭多路径选择 | 隔离分流收益的对照 |
| `ccu_multipath` | 与 CCU direct 同一实现 | AIV 动态规划 + CCU direct/alternate | 实验组 |

单机 CCU 模式保留原生统计 HCCL AllGather，并复用结果；payload 和 MX scale 用 CCU。多机分层模式的计数协议、跨机 payload、机内 payload 都由 CCU 执行；HCCL 仍用于初始化、资源管理与 bootstrap。不能将“payload 全 CCU”解释为进程中完全没有 HCCL API。

**本方案不是网络服务，也不是任意平台通用的 HCCL 替代品。** 它依赖 A5 CCU 和实际可用的 UB_CTP/EID 转发路径。L1 可用、模型峰值下降、出现分流，都不自动保证实际时延下降。

## 2. 代码和二进制在哪里

下列提交是本文核对过的代码基线；分支以后可能更新，交付和测试时同时记录 SHA。

| 组件 | 仓库 / 分支 | 本文核对提交 | 作用 |
| --- | --- | --- | --- |
| CCU 内核及独立测试 | [COLDTEA-L/sgl-kernel-npu](https://github.com/COLDTEA-L/sgl-kernel-npu/tree/feature/dsv41-ccu-transport)，`feature/dsv41-ccu-transport` | `671771a96415992ed845a99753eda5a170a43555` | AIV、CCU builder、C ABI、原生布局 raw transport、分层 Dispatch/Combine |
| vLLM Ascend 适配 | [COLDTEA-L/vllm-ascend-v41-private](https://github.com/COLDTEA-L/vllm-ascend-v41-private/tree/feature/dsv41-prefill-ccu-integration)，`feature/dsv41-prefill-ccu-integration` | `40e136b1bac8c635c0466a8e1c0817ca35004b68` | 配置开关、dispatcher、stream 和数据布局适配 |
| 无接入改动的原生参考 | 同一 vLLM Ascend 仓库 | `f171c530052a51c5341b34d071ed95d63f750477` | 原始 native 版本；不是最新 upstream/main |

内核目录是 `sgl-kernel-npu/examples/a5_hierarchical_ep/`。构建产物必须成对部署：

- `build_vector/libhierarchical_ep.so`：Host C ABI 与 CCU 程序注册/下发。
- `build_vector/libhep_device.so`：AIV Device 内核。须与前者来自同一次构建，放在同一目录。

`HEP` 是本仓库分层 EP 实现使用的名称前缀，不是另一套模型。`hep_*` 是该实现导出的 C 函数。

## 3. “接入端口”到底是什么

这里主要指**调用接口和替换点**，不是新开的 TCP/HTTP 服务端口。

| 接入层次 | 接口 / 位置 | 谁使用 |
| --- | --- | --- |
| 配置入口 | `vllm_config.additional_config["ccu_moe"]` | 模型启动配置维护者 |
| 框架通信选择 | `ascend_forward_context.py::select_moe_comm_method`，以及 `moe_comm_method.py::AlltoAllCommImpl._get_token_dispatcher` | vLLM Ascend 后端维护者 |
| MoE 输入输出边界 | `TokenDispatcherWithCcu.token_dispatch()` / `token_combine()` | 原有 MoE 执行流程 |
| 单机字节传输替换点 | `TokenDispatcherWithCcu._all_to_all()` → `CcuRuntime.transfer()` | 通信适配层；一般不需要模型层手工调用 |
| 原生布局底层 ABI | `hep_transport()` | 直接对接 C/C++ 或其他框架的人 |
| 多机分层底层 ABI | `hep_dispatch_v2()` / `hep_combine()` | 分层 dispatcher |
| 物理通信端点 | 本端/对端 EID、IO die、预注册 channel | runtime 初始化负责发现、校验和注册 |

不需要另起一个“多路径服务”，也不需要将 token 发到 localhost 的某个端口。保留 vLLM 原有 API 服务端口、分布式 rendezvous 和 KV connector 端口配置；这些与 CCU 数据面 EID 不是同一种东西。`HCCL_SOCKET_IFNAME`、`HCCL_IF_IP` 等按实验机网络填写，不能照搬旧机器地址。

**不要全局替换 `torch.distributed.all_to_all_single`。** 仅替换本 MoE dispatcher 的 payload/scale 传输，避免误改 attention、KV transfer 或其他 collective。

### 3.1 已有接入分支的调用链

```text
模型已有 router 产生 topk_ids / topk_weights
    ↓
MoE 通信选择：开启 ccu_moe 后使用 ALLTOALL 接口语义
    ↓
AlltoAllCommImpl._get_token_dispatcher()
    └─ TokenDispatcherWithCcu
        ├─ token_dispatch(MoETokenDispatchInput)
        ├─ 原有专家 GEMM 消费 Dispatch 输出
        └─ token_combine(expert_output, combine_metadata)
```

`ALLTOALL` 在这里是框架接口类别；选择它不意味着 payload 仍走 HCCL AllToAllV。开启 CCU 后，payload 最终通过 `hep_transport` 或分层 CCU 内核发送。

关闭配置时，原生选择器仍按原有条件选择 AllToAllV / MC2。开启 CCU 时，当前实现固定选择上述 ALLTOALL 接口，**没有根据 token 数自动切回 MC2**。因此小流量对比必须记录 native 实际选了哪条路径，不能强制 native AllToAllV 后声称代表默认性能。

### 3.2 移植到另一个 vLLM Ascend 分支时的文件清单

以 [适配提交 40e136b1](https://github.com/COLDTEA-L/vllm-ascend-v41-private/commit/40e136b1bac8c635c0466a8e1c0817ca35004b68) 为准，按接口移植，不按行号打补丁：

| 文件（相对 vLLM Ascend 仓库根目录） | 职责 |
| --- | --- |
| `vllm_ascend/ops/fused_moe/ccu_config.py` | 配置解析、prefill/EP/eager 等使用条件检查 |
| `vllm_ascend/ops/fused_moe/ccu_dispatcher.py` | 原生布局继承、单机/多机选择、metadata 所有权 |
| `vllm_ascend/ops/fused_moe/ccu_transport.py` | persistent runtime、CPU-group bootstrap、C ABI、stream 和 Tensor 生命周期 |
| `vllm_ascend/ops/fused_moe/token_dispatcher.py` | 将原生计数汇集和 payload AllToAll 提取为可覆写边界，默认仍调用原生实现 |
| `vllm_ascend/ops/fused_moe/moe_comm_method.py` | 根据配置构造 CCU dispatcher，避免初始化不使用的 MC2 实现 |
| `vllm_ascend/ascend_forward_context.py` | dedicated prefill opt-in 后选择对应接口语义 |
| `vllm_ascend/envs.py` | task-queue 设置的读取 |

不要只复制 `ccu_dispatcher.py` 而漏掉前述选择器和原生扩展点，否则可能根本没有执行 CCU。移植后检查实际 import 路径和运行标记，不能只看启动命令里出现 `ccu_multipath`。

## 4. 方案如何执行

### 4.1 单物理节点：原生处理 + CCU 通信

```text
Dispatch
原生统计 / permutation / 按配置量化
    ↓
原生 HCCL 汇集专家计数 → 适配层得到设备端 int64 M[src,dst]
    ↓
CCU runtime：本地 D2D staging → Host 提交 CCU 与 AIV
    ↓
AIV 按当前 M 做 planning → 写 XN / 置 CKE gate
    ↓
CCU 交换地址/错误状态 → direct + alternate + self 数据传输
    ↓
CCU 写 Done → AIV 确认完成 → 本地 D2D 写入原生输出布局
    ↓
原生专家排序 → 原有专家 GEMM

Combine
原生准备返回布局 → 使用本次 Dispatch 的 M 转置
    ↓
CCU 反向传输 → 原生逆排列及加权归并 → 模型后续层
```

这个 native-layout transport 已经拿到了计数矩阵，因此**其内部不再重复交换计数**。MXFP8 scale 和 payload 分开保持原生格式；BF16 Dispatch/Combine 各一次 raw transfer，MXFP8 Dispatch 两次（scale、payload）、Combine 一次。每次 raw transfer 使用一个 CCU 下发和一个 AIV 下发；原生统计、量化、排列等另有自己的操作，不能把整个单机 MoE 流程说成总共只有两个 kernel。

本地输入/输出目前经过注册 arena 的 D2D staging。这些复制与 planner、地址握手都计入耗时，**不是零拷贝**，也不应在对比中扣掉。

### 4.2 多物理节点：节点去重/归并 + CCU 通信

以 EP32、每机 8 卡，来源 rank 0 的 token 命中 rank 9 和 10 为例：

| 顺序 | Dispatch | Combine |
| --- | --- | --- |
| 1 | 各 rank Host 提交本卡融合 AIV + CCU 程序 | 专家输出就绪后，各 rank Host 提交 Combine 程序 |
| 2 | AIV 按 token/目标节点去重，CCU 交换阶段一计数 | AIV 复用 Dispatch 反向映射，先做本卡加权归并 |
| 3 | CCU 将一份首副本从 rank 0 跨机发到 primary rank 9 | AIV 针对节点内汇集做 planning，CCU 将 rank 10 的贡献发到 rank 9 |
| 4 | rank 9 AIV 构建 fanout；CCU 汇集阶段二计数到各卡 HBM | rank 9 AIV 将本节点贡献归并为一份节点结果 |
| 5 | AIV 此时做机内 planning；CCU 按 direct/alternate 从 rank 9 分发到 rank 10 | CCU 从 rank 9 跨机返回 rank 0；rank 0 AIV 汇总各节点结果 |
| 6 | AIV 展开专家输入，保存反向映射；适配层完成原生专家布局 | 恢复来源 token 顺序，返回 BF16 输出 |

多路径位置不同：**Dispatch 在机内 fanout 前；Combine 在机内汇集前。** 跨机基础路径也由 CCU 执行，但当前机内 planner 不重新优化跨机目的地。计数缓存和反向映射必须属于同一次 Dispatch。

primary rank 9 要在本卡 HBM 接收、展开或归并。只有 alternate 中间 helper 的 IO-die 转发不落其应用 HBM；不能把“不落 HBM”宣传成整个算子无 HBM 访问。

详细的 Host/Device/AIV/CCU 分框图见 [设计讲解第 4、5 节](DESIGN_GUIDE.md)。

### 4.3 Planner、AIV、CCU 的分工

- Host 初始化发现静态候选路径、EID、die，注册 CCU 程序和内存；不逐 token 决定 helper。
- AIV block 0 读取当前阶段矩阵，结合路径、容量和可选背景预算，求解本物理节点的完整资源分配。当前是节点内各 rank 重复计算相同小问题，**不是每机 0 号卡集中规划再广播**。
- 各 rank 只发布自己的发送行：源/目的地址、direct/alternate 字节数、候选路径编号等写入 XN，再通过 CKE gate 通知 CCU。
- CCU 根据 gate 执行，写 Done/epoch；AIV 检查完成标记后进入下一阶段。CPU 不在中间收回计划再下发。
- 纯 L1、每节点不超过 8 卡且满足容量等约束时，用 `register_waterfill32` 快速求水位；通用 helper 图或不满足约束时回退参考规划器。没有更好候选时保持 direct。

“实时”指**本次调用/阶段的统计**，不是自动看见机器上所有进程的端口流量。现有 vLLM 接入没有接入外部背景流量采样服务。水位和分流比例是模型内求解结果，模型峰值下降不等于测得时间同比下降。

## 5. 模型接口：传什么、返回什么

框架维护者首先接 `token_dispatch` / `token_combine`，通常不直接操作 XN、CKE 或裸指针。

### 5.1 Dispatch 的输入输出

调用签名：`TokenDispatcherWithCcu.token_dispatch(token_dispatch_input)`。

| 字段 | 约定 |
| --- | --- |
| `hidden_states` | 当前 rank 的设备端 BF16 `[T, H]`，在原生量化之前传入；各 rank 的 T 可不同，也可为 0 |
| `topk_ids` | `[T, K]` 的全局逻辑专家编号；由原有 router 产生，不是 rank 编号 |
| `topk_weights` | `[T, K]` 的路由权重；不丢弃重复专家槽贡献 |
| `routing` | 原生 `MoeRouterInput`，包含 expert map、权重应用位置等约定；当前要求静态连续专家布局、在输出侧加权 |
| `quant` | 原生 `MoEQuantParams`，支持 NONE / W4A8MXFP / W8A8MXFP 对应路径；MX scale algorithm 必须为 0 |

返回原生 `MoETokenDispatchOutput`：`hidden_states` 是按本地专家组织的输入，`dynamic_scale` 在量化时携带对应 scale，`group_list` / `group_list_type` 描述分组，`combine_metadata` 是后续归并必须原样传回的对象。专家 GEMM 沿用原有调用和分组解释，不在本文重新定义。

### 5.2 Combine 的输入输出及所有权

调用签名：`token_combine(hidden_states, combine_metadata, bias=None)`。

- 输入 `hidden_states` 是本次专家 GEMM 输出，当前要求 BF16；行归属必须与 Dispatch 输出一致。
- `combine_metadata` 必须是**同一 dispatcher 最近一次未消费 Dispatch**返回的那个对象，不能复制重建或跨 batch/层混用。
- 输出是恢复到来源 rank、来源 token 顺序的 BF16 `[T, H]`。
- 同一 dispatcher 不允许前一 Dispatch 尚未 Combine 就发起下一 Dispatch；量化模式也不能在 runtime 创建后切换。
- 多机节点归并使用 FP32 累加和 BF16 partial wire，舍入点可能不同于原生扁平归并；应使用既定数值测试，不承诺逐 bit 一致，也不放宽容差掩盖错路由。

框架调用关系示意（不是独立运行脚本，输入对象由既有 MoE 流程提供）：

```python
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input

inputs = build_token_dispatch_input(fused_experts_input=fused_experts_input)
dispatched = dispatcher.token_dispatch(inputs)
# 原有专家 GEMM 使用 dispatched.hidden_states / dynamic_scale / group_list 等。
# 得到 expert_output 后：
output = dispatcher.token_combine(expert_output, dispatched.combine_metadata)
```

## 6. 通信接口：直接接传输层时的约定

### 6.1 Python 原生布局传输

`CcuRuntime.transfer(tensor, matrix, input_splits, output_splits, transpose=False)`：

| 参数 | 约定 |
| --- | --- |
| `tensor` | 本 rank NPU 上连续 Tensor，按目的 rank 连续分段；原生排列逻辑负责生成它 |
| `matrix` | 同一 NPU 上连续 `int64 [EP, EP]`；所有 rank 内容相同；`M[s,d]` 是记录数，不是字节数 |
| `input_splits` | 长度 EP，本 rank 向每个目的 rank 发送的记录数，和等于 `tensor.shape[0]` |
| `output_splits` | 长度 EP，本 rank 从每个来源 rank 接收的记录数 |
| `transpose` | Dispatch 为 false；Combine 为 true，仍传原始 Dispatch 矩阵，由 runtime 解释其转置 |
| 返回值 | 与输入相同 dtype/尾部形状，首维为接收记录总数，按来源 rank 分段；后续仍由原生逻辑做专家排序或逆排列 |

对 rank `r`，Dispatch 的 input/output splits 分别等于 `M[r,:]` / `M[:,r]`；Combine 对调。scale 与 payload 的记录数和记录顺序必须一致，不能只传 payload 而漏掉 scale。

每行字节数 = `element_size × product(shape[1:])`，目前要求是 32 字节的倍数。例如 H=5120 时，BF16 行是 10240 B、MXFP8 payload 行是 5120 B，原生 E8M0 scale 行可为 160 B。**这不是旧矩阵微基准的带对齐 wire record 格式。** 不要把 5312 B 等旧测试记录宽度直接填进 native payload 调用。

### 6.2 C ABI 与初始化顺序

签名以仓库 [api.h](api.h) 为准，核心 raw 传输接口如下：

```c
int hep_transport(void* handle, void* stream,
                  const void* input, void* output, const void* matrix,
                  uint64_t send_rows, uint64_t recv_rows, uint64_t row_bytes,
                  uint32_t transpose, uint32_t direct_only);
```

`input` / `output` / `matrix` 都是 Device 指针；`stream` 是调用方 ACL stream，不是 Python stream 对象地址。`handle` 是持久化 opaque runtime。`direct_only=1` 强制 direct，0 允许 planner 选多路径。

初始化顺序（已有 `CcuRuntime` 完整封装，优先使用它）：

```text
所有 EP rank 对齐配置与 EP rank 顺序
  → rank 0 生成 root info，通过对应 EP CPU group 广播
  → hep_create_v2：arena / 拓扑 / channel / CCU 资源初始化
  → hep_configure：AIV 档位与计数复用配置
  → 单机 raw 模式再调用 hep_transport_configure（fresh handle，collective）
  → 多轮 hep_transport，或多机 Dispatch/Combine 成对调用
  → 等待未完成工作结束 → hep_close
```

不要混用 raw-only handle 和 hierarchical handle。`hep_transport_configure` 会把新 handle 配置为 raw-only；它不能随后拿来调用分层 Dispatch/Combine。多机由适配层调用 `hep_prepare_iteration` 更新实际 token 数，再调用 `hep_dispatch_v2` / `hep_combine`。

`hep_dispatch_v2` 的 `ranks` / `experts` 分别是 `[T,K]` 的目标 rank 和目标卡内专家编号，区别于模型层的全局 `topk_ids`；适配层按连续专家布局完成转换。不要将这两套入口的数据语义混在一起。

### 6.3 异步、stream、资源与错误

- raw 传输把工作提交到绑定的调用方 stream；返回成功表示成功提交，不表示 Host 此时已可读取结果。同 stream 后续工作按提交顺序消费输出；跨 stream 需调用方建立事件依赖。
- 当前 runtime 绑定单个 stream，不支持并发 multistream forward / graph replay。同一 runtime 的 Tensor 和矩阵必须保持有效至完成；现有 Python 封装使用 `record_stream` 维护分配器生命周期。
- 所有 EP rank 按相同 collective 顺序参与，包括 T=0 的 rank；不能因为本卡没有 token 就跳过调用。
- 在 Python 进程启动前设置 `TASK_QUEUE_ENABLE=0`，保证 torch_npu producer 与外部 C API 的提交顺序；`producer_sync=true` 是有额外同步成本的诊断方式，不作为免费的替代。
- runtime 对每个 dispatcher 首次使用时延迟创建，后续复用；不要放在每次 forward 的新建对象中。要在实际多层模型上检查总 arena/CCU 资源占用，不能把单个 handle 的成功当成全模型资源验证。
- 读取 host 输出或诊断前按接口同步；`hep_last_error` 提供错误信息。分层适配目前会在 Dispatch/Combine 中同步以取得动态行数或上报错误，这些成本必须计时。
- peer 错误/超时后不要继续复用已失败 communicator；保留首个 rank/API 与 plog，结束该测试组，修复后用新进程重试。

## 7. 如何启用：最小配置与使用条件

### 7.1 环境和模型约束

| 项目 | 当前要求 |
| --- | --- |
| 硬件 | Ascend A5；有可用 CCU 资源和对应 UB_CTP 路径，不是任意 8 卡 NPU 都等价 |
| CANN | 目标环境 CANN 9.3.0；用目标容器自身的头文件/库重编译，不强制降到 9.2.0 |
| 角色 | dedicated prefill，`kv_role=kv_producer` 且 `prefill_worker=true` |
| 并行 | EP 开启、TP=PP=PCP=1；例如 8 卡时 DP8/TP1/EP8，而非八个独立单卡进程组 |
| 执行 | eager；不支持当前实现下的图捕获、并发多 stream forward |
| 专家 | 静态连续均匀分配；无 EPLB、冗余专家、LoRA；专家数能被 EP size 整除 |
| dtype | 输入 BF16，Dispatch BF16 或 MXFP8 E4M3/E8M0，Combine BF16；非 fused-MC2 接入 |
| 拓扑 | `nodes`、`dies` 均按 EP rank 顺序填写，不按想当然的物理卡编号顺序填写 |

EP size 不写死为 8 或 32；路径选择依据物理节点映射。EP16/32/64/128 的具体可用性仍受专家布局、硬件拓扑和资源限制。软件支持配置与 CPU 测试，不等于这些规模全部上机通过。

### 7.2 EP8 配置示例

将下面对象**合并进现有** `--additional-config`，保留已有 DeepSeek v4.1 模型设置、量化和 KV connector 配置：

```json
{
  "ccu_moe": {
    "backend": "ccu_multipath",
    "prefill_worker": true,
    "library": "/work/ccu-evaluation/sgl-kernel-npu/examples/a5_hierarchical_ep/build_vector/libhierarchical_ep.so",
    "nodes": [0, 0, 0, 0, 0, 0, 0, 0],
    "dies": [0, 0, 0, 0, 1, 1, 1, 1],
    "token_bound": 4096,
    "aiv_blocks": 16,
    "enable_l1": true
  }
}
```

`dies` 只是历史机器示例，必须用本机实际端点信息校验；不同 rank 的本地 die 可以不同。`token_bound` 是每 rank 的共同最大 token 上界，须覆盖 scheduler 及 profile/dummy 调用，实际 T 仍可不等长或为零，**不补假 token**。

`capacity` 可选，默认 `EP × token_bound × top_k`，是每卡记录容量上界，可能占用大量 HBM；接入团队应按负载与容量校验选值，溢出必须报错而不是截断。`aiv_blocks` 支持 1/2/4/8/16，但模型接入的总体收益不能仅靠提高此值保证。纯 L1 首次验收不加 helper manifest，以免改变候选模型与 planner 引擎。

启动前统一环境：

```bash
source /usr/local/Ascend/cann/set_env.sh
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export TASK_QUEUE_ENABLE=0
```

三组分别使用 `backend=native`、`ccu_direct`、`ccu_multipath`，每组新启动模型进程，不在一次 forward 内切换。decode worker 不启用 CCU 配置。native 组也使用相同 queue/eager 条件，便于隔离通信后端差异；如要和原生产 graph/queue 模式比较，另列一组，不混为路径收益。

### 7.3 EP32 改什么

- 组成同一个 EP32 group，四台物理节点各 8 卡，不能四台各自 standalone 启动 EP8 后称为 EP32。
- `nodes` 填 32 项，例如 `[0]*8 + [1]*8 + [2]*8 + [3]*8`；`dies` 填实际 32 项本地 die。
- 所有 rank 加载相同代码和库，保证 config、dtype、容量与 collective 次序一致。
- 自动进入 hierarchical dispatcher；跨机基础 payload 由 CCU 发送，机内 fanout/汇集使用多路径。跨机通道不可用时明确失败，不静默用 HCCL payload 代替。

端点发现、互为对端的 EID 校验和路径目录在 runtime 里完成；模型侧不需要自己给每条 token 路由找 EID。当前 EP8 环境只能先验收单机接入，多机物理行为需要对应机器验证。

## 8. 不依赖模型权重的最短接入验证路径

下面只使用已交付脚本。它能验证通信接口和完整 Dispatch/Combine，不需要先恢复大模型权重，也不替代模型验收。

### 8.1 拉取固定代码并构建

新建干净目录；不覆盖旧实验工作区。以下目录为容器内示例：

```bash
mkdir -p /work/ccu-evaluation
cd /work/ccu-evaluation
git clone --branch feature/dsv41-ccu-transport https://github.com/COLDTEA-L/sgl-kernel-npu.git
git -C sgl-kernel-npu checkout --detach 671771a96415992ed845a99753eda5a170a43555
git clone --branch feature/dsv41-prefill-ccu-integration https://github.com/COLDTEA-L/vllm-ascend-v41-private.git
git -C vllm-ascend-v41-private checkout --detach 40e136b1bac8c635c0466a8e1c0817ca35004b68
export SGL_KERNEL=/work/ccu-evaluation/sgl-kernel-npu
export VLLM_ASCEND=/work/ccu-evaluation/vllm-ascend-v41-private
export HEP_DIR="$SGL_KERNEL/examples/a5_hierarchical_ep"
source /usr/local/Ascend/cann/set_env.sh
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export TASK_QUEUE_ENABLE=0
export PYTHONPATH="$VLLM_ASCEND:$HEP_DIR:${PYTHONPATH:-}"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$VLLM_ASCEND/tests/ut/ops/fused_moe/test_ccu_prefill.py" -v
HEP_PAYLOAD_IMPL=vector BUILD_DIR="$HEP_DIR/build_vector" bash "$HEP_DIR/build.sh"
python3 "$HEP_DIR/native_replay_runtime.py"
```

这里假设已有与 `f171c530` 兼容、原生算子可工作的 vLLM/torch_npu/vLLM Ascend 环境。**设置 PYTHONPATH 只切换 Python 源码，不会自动安装原生 C++ 扩展。** 若新 checkout 缺少原生扩展，按该分支的构建/安装方式补齐并验证其来源；不要盲目升级 vLLM、torch 或使用不匹配的旧 `.so`。预检须确认实际导入该 checkout、原生算子可加载。

要求 CPU checks、`NATIVE_TRANSPORT_PLAN_PASS`、`ABI_CHECK PASS`、`BUILD PASS`、`NATIVE_REPLAY_RUNTIME_PASS`。Host/Device protocol=3、raw transport ABI=1。旧容器中是否已经有多路径 `.so` 不是依据，应重新构建这两份库。

### 8.2 两卡、EP8 raw transport 冒烟

确认卡空闲，按实际物理卡可见性和 die map 执行：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  "$VLLM_ASCEND/tests/e2e/ccu_prefill/ccu_transport_smoke.py" \
  --library "$HEP_DIR/build_vector/libhierarchical_ep.so" --dies 0,0

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$VLLM_ASCEND/tests/e2e/ccu_prefill/ccu_transport_smoke.py" \
  --library "$HEP_DIR/build_vector/libhierarchical_ep.so" --dies 0,0,0,0,1,1,1,1
```

要求 `CCU_TRANSPORT_SMOKE_PASS` 且 rounds=24。覆盖不对称计数、零 token rank、全空调用、转置、重复调用与 160 B scale 行等；这一步证明字节传输正确，不要求每个 fixture 必须分流。

### 8.3 原生布局完整 Dispatch/Combine 回放

```bash
cd "$HEP_DIR"
for dtype in bf16 mxfp8; do
  python3 -m torch.distributed.run --standalone --nproc_per_node=8 benchmark_moe_replay.py \
    --integrated-ccu --nodes 0,0,0,0,0,0,0,0 --dies 0,0,0,0,1,1,1,1 \
    --steps 0 243 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
    --width 5120 --dispatch-aiv 16 --combine-aiv 16 \
    --library "$HEP_DIR/build_vector/libhierarchical_ep.so" \
    --warmup 2 --iterations 3 --output-dir "logs/handoff/smoke_$dtype" || exit 1
done
```

**不要漏 `--integrated-ccu`。** 不加它会测旧的自写处理路径，不是本文建议的原生布局接入。脚本使用已恢复的真实 token 路由归档和构造的激活/专家输出，验证专家归属、重复贡献、scale 和 weighted Combine；不是运行模型 GEMM，也不是只喂一张聚合矩阵。

要求 `MOE_REPLAY_SUITE_PASS`、summary `COMPLETE`、无 probe failure，以及 `CCU_MOE_RUNTIME layout=native` / `schedule.integration=native_layout`。数据和运行细节见 [原生布局传输说明](CCU_NATIVE_TRANSPORT.md) 与 [适配分支验收文档 Steps 1–5](https://github.com/COLDTEA-L/vllm-ascend-v41-private/blob/40e136b1bac8c635c0466a8e1c0817ca35004b68/docs/features/ccu_prefill_moe.md)。

### 8.4 算子性能与后续模型验证

正确性通过后，将上一命令改为 `--warmup 10 --iterations 100` 并换新输出目录；随后使用 `--all-steps` 替换 `--steps 0 243 2`，覆盖 259 个调用。保留 native/direct/multipath 全部对照、初始化耗时与库/数据 SHA。

接入模型时，只将已验证的库和配置交给现有 prefill 启动流程；无需再让框架团队重写一套 planner。真实模型还需检查：多层资源峰值、长时间重复运行、输出正确性、真实请求的 prefill 时延与吞吐。如果暂时没有权重，交付结论停在算子级，不把回放命名为端到端测试。

## 9. 如何看收益，如何向使用方表述

应同时报告以下两项，而不是只挑较大的百分比：

```text
相对原生收益 = (native 耗时 − CCU multipath 耗时) / native 耗时
分流净收益   = (CCU direct 耗时 − CCU multipath 耗时) / CCU direct 耗时
```

完整算子计时要包括原生统计、permutation、按配置量化、scale 传输、本地 staging、planner、专家布局、weighted reduction 与必要同步；初始化单独报告，专家 GEMM 在算子回放中不计入。每调用 P50 与多调用 P50 之和分开报告。需要通信诊断时，进一步比较 raw payload，不用它代替上述完整边界。

| 证据层级 | 可以说明什么 | 不能推出什么 |
| --- | --- | --- |
| CPU / 编译 / ABI | 算法及接口检查通过、目标环境能生成库 | NPU 通信正确或有性能收益 |
| 历史真实矩阵通信微基准 | 多路径在特定流量、拓扑和测试边界下有加速潜力；原实验反馈中出现过正收益 | 当前接入版比原生快、模型吞吐提升、所有负载都有收益 |
| 本文 `--integrated-ccu` 完整回放 | 相同真实路由下，原生布局接入的正确性与算子级 native/direct/multipath 差异 | 模型 attention/GEMM/scheduler 等组合后的端到端收益 |
| 实际模型 workload | 指定权重、配置、请求下的 prefill 或端到端指标 | 其他 EP 规模和硬件自动获得相同提升 |

历史反馈提到的约 18.74% / 26.07% 属于通信微基准口径；当前交付没有可重新读取的原始结果包，**不把这两个数作为本接入版本的验收成绩或收益承诺**。要正式对外引用，应附当时提交、输入 hash、dtype、拓扑、计时边界和原始 JSON，不能直接写成“DeepSeek v4.1 提速 20%”。

可用于评审的一句话：**我们交付的是可选的 prefill MoE 通信后端，单机保留原生处理，通过 AIV 动态规划和 CCU IO-die 多路径争取降低通信耗时；已经提供可独立验收的接口与回放工具，模型收益由接入团队在目标 workload 上确认。**

## 10. 接入双方的工作清单与常见问题

### 10.1 谁负责什么

| 算子/通信侧提供 | vLLM Ascend 接入侧提供或确认 |
| --- | --- |
| 两个匹配的动态库、C ABI、AIV/CCU 协议 | 兼容的 CANN/驱动、原生编译扩展与可用 CCU 资源 |
| 已实现的 dispatcher、配置开关和静态路径发现 | 正确 EP group / CPU group / rank 顺序和物理 nodes/dies |
| 同调用 metadata 管理、MX scale/字节传输 | 原有 router/专家 GEMM 输入输出约定与静态专家布局 |
| 无权重 raw smoke / 完整 MoE 回放 | scheduler 上界、实际 HBM 预算及 native 选择器行为 |
| direct/multipath 对照与诊断入口 | 有条件时的模型权重、真实请求、完整模型验收 |

### 10.2 常见误用

- **“传一张矩阵给完整 Dispatch 就行？”** raw transport 接收矩阵与已排列 payload；模型 Dispatch 还需要真实专家 ID、权重、scale 与反向映射，不能互换。
- **“native 用 AllGather，所以和 CCU 冲突？”** 单机计数 AllGather 是有意保留，原生结果直接复用；它不传 token payload。
- **“所有卡 token 数必须相同？”** 上界统一，实际数可不同或为零；collective 次序仍须一致。
- **“同一机器所有卡 die 必须相同？”** 不是，按每个 rank 的本地 die 填写并通过目录校验。
- **“EID 由 AIV 每轮查询？”** 不是。Host 初始化建目录，AIV 选择目录中的合法候选编号。
- **“没有 alternate bytes 就是失败？”** 不是；planner 可合法保留 direct。但没有实际分流时不能将时延变化归因于多路径。
- **“直接把错误改成静默 fallback？”** 当前不这样做。多 rank 路径切换必须集体一致；发生错误时保留现场，不能让部分 rank 跑 native、部分 rank 跑 CCU。
- **“以前 EP8 通过，就能保证 EP32？”** 不能。多机接口已有设计和代码，物理跨机正确性与资源验证仍需真实环境。

进一步阅读：[完整设计讲解](DESIGN_GUIDE.md)、[raw transport 约定](CCU_NATIVE_TRANSPORT.md)、[C ABI](api.h)、[vLLM Ascend 接入与验收步骤](https://github.com/COLDTEA-L/vllm-ascend-v41-private/blob/40e136b1bac8c635c0466a8e1c0817ca35004b68/docs/features/ccu_prefill_moe.md)。本文只更新交付文档，不改变运行时代码，也不包含尚未完成的迁移脚本草稿。
