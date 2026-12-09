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

### 3.3 关键改动二：单机替换 payload/scale 的 AllToAll，复用原生处理

原有 `_all_to_all()` 调用 `async_all_to_all()`。新 dispatcher 继承原生实现，在同一边界替换为 CCU 传输。下面是等价的边界差异示意，不是要求修改所有 collective 的全局补丁：

```diff
 def _all_to_all(self, tensor, output_splits, input_splits, group):
-    return async_all_to_all(tensor, output_splits, input_splits, group)
+    output = self.runtime.transfer(
+        tensor.contiguous(), self.count_matrix,
+        input_splits, output_splits, self.combining,
+    )
+    return None, output, _Submitted()
```

**这几行的含义是：“原生流程已准备好待传输的数据，现在改用我们的 CCU 传输，并以原来约定的返回形式交还接收结果。”** `self` 是当前 `TokenDispatcherWithCcu` 对象，不是模型或另一张卡。

| 代码 | 含义 |
| --- | --- |
| `tensor.contiguous()` | 待发送的本卡数据，保证连续布局；可能是 token payload，也可能是配套 MX scale。此时已由原生流程按目的 rank 分段 |
| `self.runtime` | 当前 dispatcher 持有的 `CcuRuntime` 对象，管理已初始化的 CCU 上下文、动态库和 stream，并跨调用复用 |
| `self.runtime.transfer(...)` | 我们的 Python 传输方法；校验输入、分配接收 Tensor，再调用动态库的 `hep_transport(...)` 提交实际传输，返回接收 Tensor；不是 PyTorch 自带函数，也不只是生成计划 |
| `self.count_matrix` | 本次 Dispatch 的设备端 `M[src,dst]` 记录数矩阵，由原生计数汇集结果生成，供偏移计算与 planner 使用 |
| `input_splits / output_splits` | 本 rank 发给各 rank / 从各 rank 接收的记录数；决定发送与接收 Tensor 如何分段 |
| `self.combining` | 一个布尔值：Dispatch 入口置为 false，Combine 入口置为 true。传给 `transfer` 的最后一个参数 `transpose`，表示按原矩阵还是转置矩阵解释流量；**它不是“是否开启多路径”的开关** |
| `output` | 本卡接收 Tensor，按来源 rank 分段；随后仍由原生流程做专家排序或逆排列/归并 |
| `None, output, _Submitted()` | 保持调用方原来解包三个返回值的形式；当前调用方忽略第一项，使用第二项数据，并调用第三项的 `.wait()` |

多路径是否开启由 `ccu_direct / ccu_multipath` 配置决定；`self.combining` 只标识正向 Dispatch 还是反向 Combine。

`_Submitted()` 是我们定义的轻量接口适配对象，不是一个新算子，也不是负责发送数据的对象。当前实现为：

```python
class _Submitted:
    def wait(self):
        return None
```

之所以 `.wait()` 不再额外做 Host 同步，是因为 `transfer()` 已将传输相关工作、AIV 等待 CCU Done，以及输出复制安排在调用方 stream 上；同 stream 的后续处理按顺序消费输出。`record_stream` 则负责保护 Tensor 的分配器生命周期，不能代替执行依赖。**Python 方法返回不等于设备已完成；这里依靠 stream 顺序保证正确性。** 跨 stream 使用必须另建依赖，并遵守接入手册中的任务队列约束，不能把“空 wait”照搬到任意异步传输。

被替换的是 MoE Dispatch 的 payload/scale AllToAll 和 Combine 的反向 AllToAll。原生 token 排列、量化、专家排序与加权归并继续复用；原生计数 AllGather 保留，其结果直接生成 planner 所需矩阵。

### 3.4 多机：相同模型接口，内部切换为分层 Dispatch/Combine

多机不能只用 raw AllToAll 替换实现节点去重。因此新 dispatcher 根据物理节点映射选择两种**完整的 Dispatch 流程**：

```python
# value 是 MoETokenDispatchInput：
# 含本卡 hidden_states、topk_ids、topk_weights、routing 和 quant。
if not self.ccu_config.hierarchical:
    result = super().token_dispatch(value)       # 单机：原生处理 + 覆写后的 CCU 传输
else:
    result = self._hierarchical_dispatch(value)  # 多机：分层分发 + 专家布局适配

self.active_metadata = result.combine_metadata  # 保存本次返回配对信息
return result
```

**`super().token_dispatch(value)` 为什么仍会使用我们的通信？**

这里 `super()` 指父类 `TokenDispatcherWithAll2AllV`，复用的是父类的整体处理流程；执行时 `self` 仍然是子类 `TokenDispatcherWithCcu` 的对象。父类流程调用 `self._all_to_all(...)` 时，会进入子类覆写的 CCU 方法。这就是“复用原生处理、替换通信”的具体实现。

```text
单机 super().token_dispatch(value)：
  原生统计 / 排列
    → 按配置做原生量化
    → self._all_to_all(...)：此处实际执行我们的 CCU 传输
    → 原生接收后专家排序
    → 返回 result
```

**`self._hierarchical_dispatch(value)` 做什么？**

它是我们实现的多机 Dispatch 方法：把全局专家 ID 转成目标 rank 和卡内专家编号，按配置复用原生量化，再调用 `hep_dispatch_v2()` 执行节点去重、跨机首副本传输和节点内分发。得到接收记录后，适配层完成本地专家排序、分组和反向映射封装。EP32 的跨机与机内 payload 都由 CCU 执行。后续 Combine 再通过对应分层流程调用 `hep_combine()`，不是在 Dispatch 中提前执行归并。

**`result` 是什么？不是“准备发送的 token”，而是本 rank 的专家计算所需的 Dispatch 输出。**

两个分支都返回 `MoETokenDispatchOutput`，而不是单个 Tensor 或待执行的通信计划：

| 字段 | 交给模型的内容 |
| --- | --- |
| `result.hidden_states` | 从各来源 rank 路由到**本卡专家**的输入记录，已按本地专家组织；通常为 `[N_received,H]`，N 不等于本卡原先的 token 数 |
| `result.dynamic_scale` | 量化时与上述输入逐记录对应的 scale；非量化路径通常为 None |
| `result.group_list / group_list_type` | 说明这些记录如何按本地专家分组，供原有专家 GEMM 使用 |
| `result.combine_metadata` | 将来把专家结果送回原 token 所需的配对信息；保留到 Combine 原样传回，不作为专家 GEMM 的数值输入 |

例如 rank 0 的 token 命中 rank 9 的专家，那么 rank 9 的 `result.hidden_states` 中会有该专家需要的输入记录。**此时专家 GEMM 还没有执行**；下一步才用 `result` 中的数据、scale 和分组信息运行专家计算。rank 0 的 `result` 则是路由到 rank 0 本地专家的输入，不是“rank 0 刚发出去的那批数据”。

从接口语义看，Dispatch 已涵盖准备、通信和接收后处理；从异步执行看，部分 Device 工作可能仍在 stream 中排队，后续专家计算依靠已建立的 stream 顺序消费结果，不能据此认为 Host 返回时 NPU 已完全空闲。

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
