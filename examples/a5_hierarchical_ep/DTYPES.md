# DeepSeek V4.1 prefill dtype 调用链与本算子接口

融合版的完整 CANN 9.3.0 测试顺序以 [FUSED_VALIDATION.md](FUSED_VALIDATION.md) 为准。两次硬件启动指预量化输入的 C API；自动量化仍有单独的官方算子调用。

## 源码核对结果

本次读取服务器 `/home/liuyuanwen/vllm-ascend-dsv41` 的提交 `56debc194a42d473f8c456d4850369442d694c8f`，以及 CANN ops-transformer 提交 `91de0d9959ab57be7fcbef8b0592d16c242c5955`。以下结论针对 **A5 / W4A8 MXFP**；A3 INT8 路径和强制量化 Combine 的配置需要分别处理。

1. **prefill 不是唯一固定后端。** [ascend_forward_context.py](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/ascend_forward_context.py#L318) 根据硬件策略、token 容量、EP 和 fused 配置选择 MC2、ALLTOALL、ALLGATHER 或 FUSED_MC2。大 token prefill 可进入 ALLTOALL；开启 MegaMoE 时走整体融合路径。因此本实现对齐的是分离 Dispatch / 专家计算 / Combine 的数据契约，尚不是 MegaMoE 的直接替代品。
2. **ALLTOALL Dispatch 分别传 payload 和 scale。** [token_dispatcher.py](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/ops/fused_moe/token_dispatcher.py#L475) 先重排，再调用 `DeviceOperator.npu_dynamic_quant`，分别 AllToAll 量化 scale 和 payload。A5 的 [device_op.py](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/device/device_op.py#L1250) 将 MXFP 分支交给 `npu_dynamic_mx_quant`。W4A8 激活目标类型为 E4M3FN，scale 为 E8M0。DeepSeek 默认 scale 算法为 0，见 [quantization/utils.py](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/quantization/utils.py#L47)。
3. **MC2 Dispatch 在算子内部量化。** 同文件的 [MC2 参数组装](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/ops/fused_moe/token_dispatcher.py#L160) 为 A5 MXFP 设置 `quant_mode=4`、`y_dtype=torch.float8_e4m3fn`，调用 `npu_moe_distribute_dispatch_v2` 并取得 `expand_x`、`dynamic_scale`。底层 [A5 fullmesh](https://github.com/hicann/ops-transformer/blob/91de0d9959ab57be7fcbef8b0592d16c242c5955/mc2/moe_distribute_dispatch_v2/op_kernel/arch35/moe_distribute_dispatch_v2_a5_full_mesh.h#L772) 调用 `QuantProcess` 后发送；[quant helper](https://github.com/hicann/ops-transformer/blob/91de0d9959ab57be7fcbef8b0592d16c242c5955/mc2/moe_distribute_dispatch_v2/op_kernel/moe_distribute_dispatch_v2_quant.h#L98) 明确每 32 个数一个 E8M0，scale 数量补齐为偶数，并在接收端输出对应 scale。
4. **GMM2 产生新的 BF16 Tensor。** [w4a8_mxfp4.py](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py#L470) 的 `apply_gmm2` 在输入是 BF16 或 E4M3FN 时选 BF16 输出。Combine 因而消费 BF16 专家输出，不复用 Dispatch 的 FP8 Tensor / scale。
5. **Combine 配置独立。** [ALLTOALL Combine](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/ops/fused_moe/token_dispatcher.py#L561) 搬运 GMM2 输出后反重排归并；[MC2 Combine](https://github.com/vllm-project/vllm-ascend/blob/56debc194a42d473f8c456d4850369442d694c8f/vllm_ascend/ops/fused_moe/token_dispatcher.py#L264) 的 W4A8MXFP 默认 `comm_quant_mode=0`，可被显式配置覆盖。不能从 Dispatch 的 `quant_mode=4` 推导 Combine 也为 4。底层 [A5 Combine](https://github.com/hicann/ops-transformer/blob/91de0d9959ab57be7fcbef8b0592d16c242c5955/mc2/moe_distribute_combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h#L1617) 将输入转 FP32 做累加，输出使用目标类型转换。

因此本次首先实现的模型路径是：

```text
BF16 activations
  → official device MX quantization
  → FP8 E4M3FN payload + per-32 E8M0 scales
  → two-stage Dispatch (both payload and scales preserved)
  → expert computation producing BF16
  → independent BF16 Combine with FP32 local accumulation
  → BF16 result
```

## 支持范围和调用方式

`dispatch_dtype` 支持 `torch.float32`、`torch.bfloat16`、`torch.float8_e4m3fn`；`combine_dtype` 支持 `torch.float32`、`torch.bfloat16`，可独立组合。Python 默认改为 MXFP8/BF16，旧 C API `hep_create` 仍保留 FP32/FP32 行为。当前不支持 FP8 Combine、E5M2、INT8 或 FP4 激活通信；不会静默替换这些模式。

```python
ep = HierarchicalEP(
    tokens=T, width=H, topk=K,
    groups=[r // 8 for r in range(world)],
    nodes=[r // 8 for r in range(world)],
    dispatch_dtype=torch.float8_e4m3fn,
    combine_dtype=torch.bfloat16,
)

# x: BF16 [T,H]; routes/experts: int32 [T,K]; weights: FP32 [T,K]
expert_x, expert_ids, valid_count, expert_scale = ep.dispatch_with_scales(
    x, routes, experts, weights,
)
# expert_x: E4M3FN [capacity,H]
# expert_scale: E8M0 raw bytes, uint8 [capacity,ceil(H/64),2]
# 专家层如需按 expert 排序，payload、scale 必须使用同一排列。
# 专家输出须恢复为 Dispatch 返回的行顺序，形状为 [capacity,H]。
result = ep.combine(expert_output_bf16)
```

BF16/FP16/FP32 输入交给 MXFP8 handle 时，Python 适配器调用官方 `torch_npu.npu_dynamic_mx_quant(dst_type=E4M3FN, block_size=32, scale_alg=0)`。量化发生在 device，但目前是单独的 device 算子下发，**未融合进自定义 AIV pack kernel**。这里复用官方量化数值规则，通信内核不自写 FP8 编码器。

已有量化结果可直接传入：

```python
q, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
expert_x, expert_ids, valid_count, expert_scale = ep.dispatch_with_scales(
    q, routes, experts, weights, dynamic_scale=scales,
)
```

预量化输入必须同时提供 scale。接受 uint8 或 torch E8M0 dtype 的连续 scale，布局为 `[T,ceil(H/64),2]`，或对应的 `[T,2*ceil(H/64)]`。E8M0 按原始位搬运，**不是 `.to(uint8)` 的数值转换**，也不是 FP32 per-token scale。输出 uint8 storage 可配合 GMM 的 `per_token_scale_dtype=torch_npu.float8_e8m0fnu` 使用。布局与 [官方 DynamicMxQuant 文档](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_dynamic_mx_quant.md) 及 vLLM A5 的 scale reshape 一致。

原 `dispatch()` 保留三个返回值；量化输出 scale 同时保存在 `ep.expert_scales`。推荐 MXFP8 调用方使用显式的 `dispatch_with_scales()`。非量化 Dispatch 的第四个返回值是 `None`。

C API 新增 `hep_create_v2`、`hep_dispatch_v2` 和 `hep_record_bytes`。dtype 编号为 0=FP32、1=BF16、2=MXFP8 E4M3FN；Combine 不接受 2。旧 `hep_create` / `hep_dispatch` 的签名保留，旧创建入口仍创建 FP32/FP32 handle。直接使用 C API 时需传预量化 FP8 payload + scale；自动量化入口属于 Python 适配器。

## 通信字节与累加精度

三种记录各自有独立 stride，按 64 字节对齐：

| 记录 | 内容 |
|---|---|
| Dispatch | 16B token header + `12*K` 路由元数据 + `H*dispatch_element_size` + MX scale 字节 |
| Combine | 16B token header + `H*combine_element_size`，不再携带 top-k 路由表或 Dispatch scale |
| 本地 accumulator | 16B header + `4*H` FP32 部分和，仅用于本地计算 |

例如 H=5120、K=6，MXFP8 Dispatch 的 scale 为 160B，整条记录为 **5376B**；BF16 Combine 记录为 **10304B**。可以调用 `ep.record_bytes()` 查询本次配置。planner、self copy、CCU 收发地址及 direct/helper 分片都用当前阶段的 wire stride，不能用最大工作区分配量代替通信量。helper 依旧只走最终目标地址的 EID Write，不增加应用层 payload 中转 HBM。

BF16 Combine 的数值过程为：

1. BF16 专家输出转 FP32，按 FP32 router weight 加权并在本 rank 累加；
2. 部分和舍入为 BF16，发给 primary；
3. primary 转 FP32 累加，再舍入为 BF16 发回源；
4. 源 rank 转 FP32 累加，最终输出 BF16。

BF16 转换使用最近偶数舍入，并保留 NaN/Inf 语义。`already_weighted=True` 时不重复乘权重。两次部分和发送增加了 BF16 舍入点，因此这个两级归并方案**不承诺与原 fullmesh 最后一次才舍入的结果逐位一致**。当前测试检查明确的分层舍入参考结果；模型接入还需评估真实 MoE 的精度误差。需要避免 BF16 中间部分和舍入时，可将专家输出转 FP32，选择 `combine_dtype=torch.float32`，并接受相应通信字节开销。

## EP8 和 EP32 验证步骤

先重新编译：`bash build.sh`。除了原有 CPU 回归，默认运行 BF16/BF16 和 MXFP8/BF16，覆盖 EP8/EP32、宽度尾部、重复专家、scale 字节对应关系、阶段切换复用和 BF16 舍入。若有 CPU PyTorch，还会对 20 万个随机 FP32 bit pattern 与 PyTorch BF16 转换交叉验证；没有 PyTorch 会明确输出 SKIPPED，不冒充通过。

EP8 完整 dtype 回归：

```bash
# 按实际 rank/物理卡顺序设置；以下为现场报告中的八卡映射。
export DIE_MAP=0,0,0,0,1,1,1,1
bash run_ep8_dtypes.sh --dies "$DIE_MAP"
```

该脚本只测试 MXFP8/BF16 和 BF16/BF16：四种逻辑分组、错误传播、各 100 轮复用、H=5120，以及 H=65/5120 的预量化输入。FP32 硬件回归不是本轮验收项。详细日志需同时出现 `HEP_DTYPE_PROFILE` 和最终 `EP8_DTYPE_SUITE_PASS`。如果只想先跑目标路径：

```bash
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --dies "$DIE_MAP" --dispatch-dtype mxfp8 --combine-dtype bf16
```

硬件测试以官方 device quant 输出为参考，逐字节比较 Dispatch payload **及其 scale**；两者与 expert ID 一起核对，能发现 scale 丢失、错位或重复。然后运行可核对的专家计算，输出 BF16，再与独立分层归并参考比较。BF16 输出容差为 `rtol=0.008, atol=0.015625`，FP32 为 `2e-5`；Dispatch 字节检查不使用容差。测试用 Gloo 交换参考数据属于验收脚本，未加入算子的 planning 路径。

验证真实多路径时，给测试命令追加当前机器生成的 `--manifest ... --require-multipath`；验证 L1 时追加 `--enable-l1`，步骤见 [FUSED_VALIDATION 第 4 步](FUSED_VALIDATION.md)。各模式都须检查实际 alternate 字节数，单纯数值通过不能证明 helper 被选中。

真实 EP32 使用 FUSED_VALIDATION.md 第 8 步的四节点 torchrun 配置，在四台都追加：

```text
--dispatch-dtype mxfp8 --combine-dtype bf16
```

仍使用 `--group-size 8 --ranks-per-node 8`，不改源码、不改 dtype 实现。EP8 逻辑分组能检验两级协议和混合 dtype，不能证明真实跨机链路通过。

当前无卡环境已完成编译与离线验证。官方量化调用、FP8/BF16 NPU Tensor 适配、CCU 多卡通信、真实专家 GMM 接入和端到端模型精度仍需有卡验证；本次没有声称这些项目已实测通过。
