# 让 MoE 通信利用更多可用带宽：AIV + CCU 动态多路径方案

> 面向 DeepSeek v4.1 prefill 与 vLLM Ascend 团队的首次技术交流。重点回答：解决什么问题、为什么有效、如何接入、已有何种收益。

## 一、目标：降低 prefill MoE 的通信等待

MoE 的专家路由会随输入变化。一批 token 可能集中发往少数 rank，使部分路径繁忙，而其他可用路径尚有余量。本方案让同一条通信流同时利用 **direct 与 alternate 两条路径**，根据当前流量动态决定路径和比例，目标是缩短 Dispatch/Combine 的通信关键路径，提升 prefill 性能。

这是一种可选的 MoE 通信后端：**单机复用原生数据处理，多机增加节点去重与归并，通信由 CCU 执行，动态选路由 AIV 完成。** 模型仍按原有 router 选择专家，专家 GEMM 继续使用原有接口。

值得接入的三个原因：

- **流量变化时可以跟着调整。** 每次读取当前阶段的流量统计，不把所有 batch 固定成同一个分流比例。
- **单机接入集中在通信边界。** 保留原生排列、量化和加权归并，避免为了更换通信而重新实现整个 MoE。
- **多机同时减少重复跨机数据。** Dispatch 对目标节点去重，Combine 先在节点内归并，再跨机返回；机内剩余通信继续使用多路径。

已有 EP8 测试提供了多路径缩短通信耗时的证据，见第四部分。接入后的评估保留 `native / ccu_direct / ccu_multipath` 三组，分别回答“是否优于原生”和“多路径本身贡献多少”。

## 二、方案：Dispatch 分发、Combine 汇集，在不同位置应用多路径

### 2.1 Dispatch：跨机只发一份，节点内再多路径分发

以 EP32、每机 8 卡为例：rank 0 的一个 token 同时命中 rank 9 和 rank 10 的专家。假设 rank 9 被选为目标节点的首副本接收者（primary）：

```mermaid
flowchart LR
  S["rank 0 · 来源节点"] -->|"① CCU 跨机发送一份 token"| P["rank 9 · 目标节点 primary"]
  P -->|"本地专家输入"| E9["rank 9 的专家"]
  P -->|"② direct：一部分字节"| D["rank 10 的专家输入"]
  P -->|"② alternate：其余字节"| H["合法 L1 / helper IO-die 路径"]
  H --> D
```

阶段一由 CCU 交换计数并发送跨机首副本。rank 9 收到后，AIV 构造节点内分发记录；CCU 汇集阶段二计数，形成 HBM 中的流量矩阵；**AIV 在此处规划机内路径和分流量，CCU 随后执行 fanout。**

direct 与 alternate 传的是互不重叠的字节段。例如 1 MiB 可分成 640 KiB + 384 KiB，接收端仍得到完整的 1 MiB；这不是把数据复制发送两遍。

### 2.2 Combine：先多路径汇集，再节点归并、跨机返回

```mermaid
flowchart LR
  E10["rank 10 · 专家结果"] -->|"① direct：一部分字节"| P["rank 9 · 节点归并" ]
  E10 -->|"① alternate：其余字节"| H["合法 L1 / helper IO-die 路径"]
  H --> P
  E9["rank 9 · 本地贡献"] --> P
  P -->|"② CCU 跨机返回一份节点结果"| S["rank 0 · 汇总各节点结果"]
```

Combine 复用本次 Dispatch 保存的反向映射和可复用计数。AIV 在**节点内汇集之前**规划多路径；节点内贡献归并后，再通过 CCU 跨机返回来源 rank。

因此，Dispatch 的多路径重点是“收到首副本之后的机内分发”，Combine 的重点是“跨机返回之前的机内汇集”。跨机基础传输同样使用 CCU；当前动态 planner 主要优化本物理节点内的资源分配。

**单机 EP8 不需要跨机去重/归并链条。** 单机直接保留原生 MoE 处理流程，对其 payload 与量化 scale 的 AllToAll 传输应用上述多路径能力。

### 2.3 通过 EID 绑定可用路径，通过 AIV 动态选择路径

初始化时，Host 从拓扑取得通信端点 EID、IO die 及合法转发关系，建立并注册候选通道。运行时，AIV 根据当前流量选择候选的 `pathIndex`；CCU 使用该候选对应的通道执行传输。

也就是说，**EID/端点描述参与建立路径，AIV 的路径索引决定本次实际用哪条已注册路径。** 不需要每轮由 CPU 查询 EID 或重新建连接，也不代表能够任意指定聚合端点组里的某根物理成员口。

alternate 可以利用合法的 L1 路径或 helper IO-die 转发。helper 无需通过自己的 AIV 收取 token 后再发送，不使用 helper 的应用层 HBM payload 缓冲。来源卡、最终接收卡和负责展开/归并的 primary 仍会访问 HBM。

### 2.4 AIV + CCU：小规模动态决策与通信执行分工

每个参与 rank 的 Host 提交本卡程序后，中间步骤由 Device 协同推进，不需要 CPU 收回计划再下发：

```mermaid
sequenceDiagram
  participant Host as 本 rank Host
  participant AIV as AIV：规划
  participant CCU as CCU：传输
  Host->>CCU: 提交预注册 CCU 程序
  Host->>AIV: 提交 AIV 程序
  Note over AIV: 读取当前阶段流量矩阵，求路径和分流量
  AIV->>CCU: 写 XN 命令，触发 CKE gate
  Note over CCU: 读取命令，握手并执行 direct + alternate
  CCU->>CCU: 等待传输及对端完成通知
  CCU-->>AIV: 写 Done = 本次 epoch
  Note over AIV: 轮询完成序号，检查错误，继续后续处理
```

- **XN** 保存地址、字节数、路径编号、完成序号等；**CKE** 是通知 CCU 开始执行的事件。
- `Done` 是我们约定的 CCU 变量槽，CCU 程序写入本轮序号，AIV 从映射地址读取；不是 CPU 写回，也不是向模型发送一条消息。
- CANN 提供变量、事件和映射接口；我们封装了命令发布、可见性保证、完成等待和错误处理。模型接入者直接调用算子，不需要实现握手。

planner 当前读取的是本次阶段统计，不是自动采集整机其他任务的实时端口占用。同机各 rank 对同一小规模问题计算计划，各自发布自己的发送行。

### 2.5 用注水法动态确定分流比例

直观上，把每条 direct 流看成一根装有流量的水柱，选择一个水位 T：

```text
较小的流：全部保留 direct
超过水位的流：direct 保留到 T，超出部分转到 alternate
共同约束：所有分流累加后，不能把共享 L1 TX/RX 压成更高的新瓶颈
```

例如，一条流有 100 单位数据，求出的 direct 水位允许保留 60，则分成 60/40；另一条只有 30 的流可以完全走 direct。比例不固定为 50/50，也不要求所有流相同。

纯 L1 规则拓扑使用小规模水位求解快速路径，依据流量及共享资源约束确定 T，不逐字节做 `T+1/T-1` 试探；通用 helper 拓扑回退到有界候选搜索。候选按节点整体的模型峰值比较，没有改善就保持 direct。一般 helper 图不承诺数学上的全局最优，模型下降仍需用实测时延验证。

## 三、怎么用：保留模型接口，在 MoE 通信边界接入

### 3.1 编译、加载、选择后端

在目标 CANN 9.3.0 环境编译算子，部署同次构建的 `libhierarchical_ep.so` 与 `libhep_device.so`。vLLM Ascend 的适配层加载动态库，在首次使用时初始化通信上下文，并在后续调用中复用。

**需要 Python 接入模块，但不需要在 DeepSeek 模型的每一层手工 import 或调用底层动态库。** 我们已经把导入和选择逻辑接进 vLLM Ascend 的 MoE 通信后端：

```python
# vLLM Ascend 的 moe_comm_method.py 内：
# 只有配置启用 CCU 时，才导入并构造这个 dispatcher。
from vllm_ascend.ops.fused_moe.ccu_dispatcher import TokenDispatcherWithCcu
```

`TokenDispatcherWithCcu` 内部再使用 `ccu_transport.py` 中的 `CcuRuntime`；后者通过 `ctypes.CDLL(config.library)` 加载编译好的 Host 动态库，调用其 C 接口。调用关系是：

```text
模型已有的 MoE 调用
  → vLLM Ascend 根据配置构造 TokenDispatcherWithCcu
  → CcuRuntime（Python 封装，管理通信上下文、stream、缓冲区）
  → libhierarchical_ep.so 的 C 接口
  → AIV / CCU 执行
```

因此部署要同时具备**已接入的 vLLM Ascend Python 代码 + 匹配的两个动态库 + 启用配置**。只编译出一个 `.so`、或只在任意模型文件中写一句 import，不会自动替换原生通信。使用我们的接入分支时，模型启动者只需配置；移植到其他分支时，由框架维护者加入第三部分展示的 dispatcher 选择和通信替换点。

模型侧通过 `additional_config.ccu_moe` 选择后端，使用同一份接入代码即可对照：

| 配置 | 行为 |
| --- | --- |
| `native` | 保留原生通信选择，可能是 AllToAllV 或 MC2 |
| `ccu_direct` | 使用 CCU 基础路径 |
| `ccu_multipath` | 使用 AIV 动态规划 + CCU 多路径 |

同时提供动态库路径、EP rank 对应的物理节点/die 映射和 token 容量上界。当前接入针对 dedicated prefill、eager、静态连续专家布局，EP 开启且 TP/PP/PCP 为 1；不是替换 decode、attention 或 KV 传输。开启 CCU 后选择 ALLTOALL 接口语义，native 对照仍保留原生选择器。

### 3.2 关键改动一：选择新的 dispatcher，专家计算接口不变

以下为接入点的精简差异示意，省略已有参数，`+` 标出新增逻辑：

```diff
 # AlltoAllCommImpl._get_token_dispatcher()
+options = ccu_options(get_current_vllm_config())
+if options is not None:
+    config = CcuMoeConfig.parse(options, ep_size, top_k)
+    return TokenDispatcherWithCcu(ccu_config=config, ...)
 return TokenDispatcherWithAll2AllV(...)
```

实际改动位于 `moe_comm_method.py`。框架仍然按 **Dispatch → 原有专家 GEMM → Combine** 执行，无需模型层编排 EID、XN 或 CKE。

### 3.3 单机：把原生 AllToAll 传输换成 CCU 传输

```diff
 def _all_to_all(self, tensor, output_splits, input_splits, group):
-    return async_all_to_all(tensor, output_splits, input_splits, group)
+    output = self.runtime.transfer(
+        tensor.contiguous(), self.count_matrix,
+        input_splits, output_splits, self.combining,
+    )
+    return None, output, _Submitted()
```

**`self.runtime.transfer()` 是我们封装的 CCU 传输接口，内部调用动态库的 `hep_transport()`。** 输入输出如下：

| 参数 / 返回值 | 含义 |
| --- | --- |
| `tensor` | 本卡待发送的 token 数据或 MX scale，已按目的 rank 分段 |
| `self.count_matrix` | 当前 Dispatch 的流量矩阵，记录每个来源 rank 向每个目的 rank 发送多少条记录 |
| `input_splits` | 本卡发给各 rank 的记录数 |
| `output_splits` | 本卡从各 rank 接收的记录数 |
| `self.combining` | false 表示 Dispatch 正向传输；true 表示 Combine 返回传输，按上述矩阵的转置解释流量 |
| `output` | 本卡通信接收到的 Tensor，按来源 rank 分段 |

`output` 是**传输结果**。Dispatch 后面还要按本地专家排序，Combine 后面还要恢复 token 顺序并加权归并；这些仍由原生流程完成。`self.combining` 控制传输方向，多路径是否开启则由后端配置决定。原生计数 AllGather 保留，其结果用于生成上述矩阵。

**为什么返回 `_Submitted()`，它的 `wait()` 在等什么？**

原生 AllToAll 异步发起通信，返回一个通信任务句柄 `handle`。调用方随后执行：

```python
_, received, handle = self._all_to_all(...)
handle.wait()
# 接着处理 received
```

这里 `wait()` 的目的，是让后续数据处理等到通信结果可用，避免读取尚未收完的数据。

换成 CCU 后，这个等待已经安排在 `transfer()` 提交的设备执行流程中：**AIV 等到 CCU 写入 Done，再完成接收结果的输出复制，随后同一 stream 才执行原生后处理。** 因此，调用方这次 `handle.wait()` 无需再增加等待操作。

为了保留原调用方式，我们返回一个带有空 `wait()` 方法的对象：

```python
class _Submitted:
    def wait(self):
        return None
```

所以，`return None, output, _Submitted()` 中，第一项是调用方忽略的占位，第二项是接收 Tensor，第三项让原有的 `handle.wait()` 调用继续成立。**等待通信完成的职责已经由设备流程承担，`_Submitted.wait()` 本身不执行等待。**

### 3.4 多机：使用分层 Dispatch，返回相同的专家输入接口

```python
if not self.ccu_config.hierarchical:
    result = super().token_dispatch(value)
else:
    result = self._hierarchical_dispatch(value)
```

`value` 是模型提供的 Dispatch 输入，包含 token 数据、top-k 专家 ID、路由权重及量化配置。两个分支做的是：

| 调用 | 执行内容 |
| --- | --- |
| `super().token_dispatch(value)` | 单机复用父类的“排列/量化 → 通信 → 本地专家排序”流程。其中调用 `self._all_to_all()` 时，会进入 3.3 中我们覆写的 CCU 传输接口 |
| `self._hierarchical_dispatch(value)` | 多机执行“节点去重 → CCU 跨机首副本传输 → CCU 节点内多路径分发 → 本地专家排序”，底层调用 `hep_dispatch_v2()` |

**两个分支返回的 `result` 都是本卡专家要消费的 Dispatch 输出，不是准备发出去的 token，也不是专家计算结果。** 类型为 `MoETokenDispatchOutput`：

- `hidden_states`：路由到本卡、已按本地专家组织的输入记录。
- `dynamic_scale`：量化输入对应的 scale。
- `group_list / group_list_type`：本地专家的输入分组信息。
- `combine_metadata`：本次 Dispatch 的配对信息，保留并传给后续 Combine。

例如，rank 0 的 token 命中 rank 9 的专家，那么 rank 9 返回的 `result.hidden_states` 中就包含该专家需要的输入。接下来原有专家 GEMM 消费这些输入；计算完成后，`token_combine(专家输出, result.combine_metadata)` 将结果归并回来源 token。多机 Combine 内部调用 `hep_combine()` 完成对应的分层归并与 CCU 返回传输。

### 3.5 模型提供什么，得到什么

| 边界 | 模型已有的信息 / 接入要求 |
| --- | --- |
| Dispatch 输入 | `hidden_states [T,H]`、`topk_ids [T,K]`、`topk_weights [T,K]`，以及原有专家布局和量化参数 |
| Dispatch 输出 | 专家排列后的输入、量化时的 `dynamic_scale`、专家分组 `group_list` / `group_list_type`、`combine_metadata` |
| 专家 GEMM | 继续消费原有 Dispatch 输出字段，执行原来的专家计算 |
| Combine 输入 | BF16 专家输出和同一次 Dispatch 返回的 `combine_metadata` |
| Combine 输出 | 恢复为来源 token 顺序的 BF16 `[T,H]`，供模型后续层使用 |

各 rank 的 T 可以不同，也可以为零。`topk_ids` 仍是全局专家 ID，适配层转换目标 rank，无需模型 router 改成“选网络路径”。MX scale 是 FP8 的配套量化缩放因子，由原生量化生成并与对应 token 一起传递。`combine_metadata` 必须原样传回，不能跨调用复用。

下面是模型调用关系示意，专家计算代表既有流程，不是一个新增的公共函数：

```text
router → hidden_states / topk_ids / topk_weights
                ↓
dispatcher.token_dispatch(原有输入对象)
                ↓
原有专家 GEMM（消费 hidden_states、scale 和专家分组）
                ↓
dispatcher.token_combine(专家输出, 同次 combine_metadata)
                ↓
模型后续层
```

接入工作的重点是换 dispatcher 和通信后端，保持这些输入输出约定；不是让模型开发者重新写 planner。完整配置、编译及无权重验收步骤放在[接入手册](VLLM_ASCEND_INTEGRATION_GUIDE.md)，首次交流无需展开全部部署细节。

## 四、已有收益：EP8 证明多路径具有实际通信价值

以下数字来自已有实验反馈，收益定义为 `(direct 耗时 − multipath 耗时) / direct 耗时`。两种边界分别列出：

| 测试 | 已有结果 | 比较边界与基线 |
| --- | --- | --- |
| EP8，f3long 真实路由对应的 259 组通信微基准 | 历史汇总反馈为 **18.74%–26.07%** | 同实现 CCU direct vs multipath；计数交换 + planner + raw payload，不含完整模型 |
| EP8，旧版完整 Dispatch/Combine，16 AIV，真实路由 idx243，BF16 | pair **8211.0 → 7907.2 µs，下降 3.70%** | 同次调用、同数据处理实现，CCU direct vs multipath |
| 同上，MXFP8 | pair **7468.2 → 7237.4 µs，下降 3.09%** | 同次调用、同数据处理实现，CCU direct vs multipath |

**这些数据说明：多路径的通信收益已经能在真实流量形态下体现出来，值得在原生处理流程上继续评估。** 微基准的百分比不能直接当作完整 MoE 或模型加速。

旧版完整算子使用自写数据处理，其 idx243 pair 仍慢于 native：BF16 native 为 2769.0 µs，MXFP8 native 为 2468.1 µs。这正是当前单机方案转向“复用原生处理，仅替换通信”的原因。上表不是新原生布局接入版的验收成绩；新接入版相对 native 的性能需要按同口径补测，不能仅因为前后处理相同就直接搬用微基准百分比。本地 staging、scale 传输、规划和同步均计入新接入版的成本。

本文暂不列模型端到端和 EP32 硬件收益表：上下文没有可核实的对应实测数据。历史 EP32/MoonEP 对比约 16% 属于带拓扑和成本假设的模拟结果，不作为多机实测或当前实现的收益下界。

测试数字为现场报告摘录，原始 JSON 当前未随本文附上。正式评审归档时，应补齐对应提交、数据 hash、配置及聚合口径。当前最有价值的下一步是：由拥有目标模型环境的团队，在相同 workload 下比较 `native / ccu_direct / ccu_multipath`，先验收完整算子，再看 prefill 时延和吞吐。

---

**交流建议：**先看目标和第二部分的两张数据流图，再展示第三部分两处接入改动，最后用第四部分区分“已有通信收益”与“下一步模型验证”。

实现参考（供会后阅读）：[模型 dispatcher 选择](https://github.com/COLDTEA-L/vllm-ascend-v41-private/blob/40e136b1bac8c635c0466a8e1c0817ca35004b68/vllm_ascend/ops/fused_moe/moe_comm_method.py#L309)、[CCU dispatcher](https://github.com/COLDTEA-L/vllm-ascend-v41-private/blob/40e136b1bac8c635c0466a8e1c0817ca35004b68/vllm_ascend/ops/fused_moe/ccu_dispatcher.py#L124)、[完整设计讲解](DESIGN_GUIDE.md)、[接入手册](VLLM_ASCEND_INTEGRATION_GUIDE.md)。

文档日期：2026-12-09。本文为方案交流材料，不改变运行时代码。
