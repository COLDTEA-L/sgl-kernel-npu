# 融合版上机验证：yuanwen_dsk / CANN 9.3.0

按 1–8 顺序执行。**本轮不要求 FP32 NPU 回归**，目标是 MXFP8 Dispatch / BF16 Combine，并以 BF16/BF16 排查量化以外的问题。旧版 100 轮 PASS 不能替代新版验证。以下命令在有卡机器的 `yuanwen_dsk` 容器内运行。

## 1. 拉取、环境和编译

保留现场未提交修改，不执行 reset/clean。工作树干净时：

```bash
cd /home/l00934901/sgl-kernel-npu-hier-ep
git status --short
git ls-remote --heads origin feature/aiv-ccu-hierarchical-ep
git fetch origin +refs/heads/feature/aiv-ccu-hierarchical-ep:refs/remotes/origin/feature/aiv-ccu-hierarchical-ep
git switch feature/aiv-ccu-hierarchical-ep
git merge --ff-only origin/feature/aiv-ccu-hierarchical-ep
git rev-parse HEAD

# 该容器实际为 9.3.0。若安装路径不同，改成实际 9.3.0 的路径。
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
cd examples/a5_hierarchical_ep
mkdir -p logs
set -o pipefail
bash build.sh 2>&1 | tee logs/build_fused_cann93.log
```

不强制安装 9.2.0，不混用它的头文件或二进制。保存 `bisheng --version`、torch/torch_npu 版本、实际 CANN 路径、driver 版本和 git SHA。先检查卡空闲；不能仅凭 rc=7 就断定资源被其他程序占用。

必须出现 `STAGE_POLICY_PASS`、`CPU_SUITE PASS`、`ABI_CHECK PASS`、`BUILD PASS`；安装了 CPU torch 时还应有 `TORCH_BF16_ORACLE_PASS`。CPU 默认覆盖 BF16/BF16、MXFP8/BF16 与 EP32 语义。FP32 API 保留，只有主动设置 `HEP_TEST_LEGACY_FP32=1` 才增加其离线回归。

编译通过没有实际执行 CCU 注册程序。下面的第 2 步是必需的。

## 2. 双卡和 EP8 BF16 控制链路

先用实际物理卡 0、1（两者在现场均使用 die 0）：

```bash
timeout --kill-after=10s 300s torchrun --standalone --nproc_per_node=2 test_distributed.py \
  --group-size 2 --dies 0,0 --dispatch-dtype bf16 --combine-dtype bf16
```

再验证完整八卡，包含 die 1。以下 DIE_MAP 来自现场报告，必须与当前可见卡及 LOCAL_RANK 顺序一致：

```bash
export DIE_MAP=0,0,0,0,1,1,1,1
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --dies "$DIE_MAP" --dispatch-dtype bf16 --combine-dtype bf16
```

每个 rank 需要看到：

```text
HEP_CATALOG_VERIFIED ... reciprocal_eids=1
HEP_REGISTER_PASS ... kernels=1 ... shared_mapping_stable=1
HEP_EXECUTION_PROFILE ... aiv_launches=1 ccu_launches=1 runtime_hccl_calls=0
HEP_ITER_PASS ...
HEP_DISTRIBUTED_PASS world=8 ...
```

现在每 rank 只注册一个共享字节传输程序，不再是 7 个 peer kernel。若失败，记录失败的具体 API、rank、die、world、path 数；不要套用旧版“第 3 个 kernel 注册失败”的解释。

可另用现场已验证的设备可见性设置选择物理卡 0、4，并用 `--dies 0,1` 测不同本地 die。不能在物理卡 0、1 上仅改参数冒充这一测试。

## 3. 目标 dtype 完整功能与 100 轮复用

```bash
bash run_ep8_dtypes.sh --dies "$DIE_MAP"
```

该脚本仅执行：

- MXFP8/BF16 和 BF16/BF16：group-size=1/8/4/2；非法 rank、容量不足的全 rank 错误传播；
- 两种 dtype 各自 100 轮 handle 复用，spread/hot/local 流量交替；
- H=5120、K=6 的目标宽度；
- MXFP8 预量化输入，H=65 的尾部 scale 和 H=5120；默认 MXFP8 用官方 device quantization。

要求最终 `EP8_DTYPE_SUITE_PASS`。每份 100 轮日志应有 800 个 `HEP_ITER_PASS`，每 rank 的 epoch 为 0..99。新版 sequence 是每轮 Dispatch +4、Combine +4；第 100 轮最终为 800，不再用旧版 2800 当判据。

测试逐字节比较 FP8 payload、E8M0 scale 和 expert ID 的对应关系；BF16 Combine 与独立分层舍入参考比较，容差 rtol=0.008、atol=0.015625。参考生成和 Gloo 交换只属于测试，不参与算子 planning。

设备 metrics 必须满足：

| | Dispatch | Combine |
|---|---|---|
| `plan_calls` | 1 | 1 |
| `plan_phase`（0 起始） | 1 | 2 |
| `metadata_rounds` / `payload_rounds` | 2 / 2 | 2 / 2 |
| 可以非零的 `relay_bytes[4]` | 仅 index 1 | 仅 index 2 |

测试已有这些断言。group-size=1 没有非 self 的节点内分发/汇集，因此不要求产生 alternate 流量；脚本会为此项移除 `--require-multipath`。EP8 逻辑分组不是物理 EP32 跨机证明。

## 4. 真正的 direct + helper / L1 与预算验证

从当前机器生成 EID 目录，禁止复制其他机器的标识：

```bash
python3 prepare_manifest.py --devices 0,1,2,3,4,5,6,7 --dies "$DIE_MAP" \
  --output-dir logs/topology_ep8

timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 8 --dies "$DIE_MAP" --manifest logs/topology_ep8/peer_plan.tsv \
  --require-multipath --iterations 100 --tokens 8 --width 5120 \
  --dispatch-dtype mxfp8 --combine-dtype bf16
```

需要正确数值、实际 alternate_flows>0；`dispatch_plan` 和 `combine_plan` 中观察 kind=1 的合法 helper、非零 alternate_bytes。不要求每轮都有分流（local 模式没有必要）；但必须保存两个方向各自的选择证据。`debug_plan()` 在 Combine 结束后返回阶段 1 的计划快照，不会被直接返回阶段覆盖。

验证同节点 L1：

```bash
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 8 --dies "$DIE_MAP" --enable-l1 --require-multipath \
  --dispatch-dtype mxfp8 --combine-dtype bf16

timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 8 --dies "$DIE_MAP" --enable-l1 --background-bytes 1073741824 \
  --require-no-l1 --dispatch-dtype mxfp8 --combine-dtype bf16
```

第一项要看到 kind=2 的分流。第二项由脚本断言两方向都没有可选 L1 payload。该参数仅注入预算，不会真的制造 1 GiB 背景网络流量。

helper+L1 共存时同时传 `--manifest ... --enable-l1`。helper EID Write 的目标为最终接收卡，无应用层 helper HBM 中转；硬件端口和实际中转带宽仍应由现场计数器确认。不同负载若选择同一 helper 不代表失败；若声称动态切换，必须提供对应负载和路径变化证据。

## 5. 强制 direct 的同执行器正确性对照

```bash
timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 8 --dies "$DIE_MAP" --manifest logs/topology_ep8/peer_plan.tsv --enable-l1 \
  --direct-only --iterations 100 --tokens 8 --width 5120 \
  --dispatch-dtype mxfp8 --combine-dtype bf16
```

需要相同数值检查全部通过，plan_calls=0、alternate 字节为 0。仍使用相同的计数交换、pack、归并和握手；这里只禁用候选搜索和分流。BF16/BF16 再重复一次。

## 6. 性能：先隔离多路径收益，再做模型对照

前五步通过后才计时。微基准预量化、预分配所有 Tensor，直接调用 C API，按 direct / multipath / multipath / direct（ABBA）次序运行。

```bash
timeout --kill-after=15s 1200s torchrun --standalone --nproc_per_node=8 benchmark_fused.py \
  --group-size 8 --dies "$DIE_MAP" --tokens 64 --width 5120 --topk 6 \
  --dispatch-dtype mxfp8 --manifest logs/topology_ep8/peer_plan.tsv --enable-l1 \
  --require-multipath --warmup 10 --iterations 100 --output logs/bench_mxfp8_t64.json
```

随后对 BF16/BF16 重复；tokens 至少覆盖 8、64、256，pattern 覆盖 spread/hot/local。hot/local 可能没有可分流的节点内 payload，测试这两档时不加 `--require-multipath`。L1 高背景预算场景也应去掉此要求。

输出每轮最慢 rank 的 Dispatch、Combine、两者合计的 ACL event 时间，以及 Host enqueue+同步的 wall time，汇总 P50/P90/mean。`latency_reduction_pct` 大于 0 才表示缩短，负值必须原样保留。零 alternate 不能称作多路径性能测试成功。

ACL events 由 C API 直接记录在 AIV caller stream 上，最终 AIV 已等待 CCU 完成；不使用异步 torch 事件队列插入错误的位置。原始每 rank 样本保存到 JSON。主机参考校验、分配、初始化、MX quant 和真实专家 GEMM 不在计时区间。该微基准使用合成 BF16 专家输出，不代表完整 MoE 或模型时延。

另用现场 `msprof` 对低迭代次数的微基准采样，确认每个 C API 算子实际为一个 DispatchKernel/CombineKernel 加一个 CCU 执行，热路径没有 HCCL AllGather、逐 peer SubmitKernel/WaitKernel。不要仅凭 `HEP_EXECUTION_PROFILE` 静态标记宣称 trace 已验证。不同 profiler 版本的启动方式以现场工具为准。

比较 MoonEP/原生算子时，必须固定路由、dtype、scale、容量、权重、归并精度规则及计时边界。测试框架里的 CPU reference 与 Gloo 不计入算子时间。报告模拟收益与实测收益时分开列出；单 AIV pack 的逐行复制、两轮 metadata、阶段屏障可能仍主导时延。

## 7. 无跨机环境时可完成的 EP32 检查

`build.sh` 的 CPU suite 已运行 EP32 4×8 的 BF16/BF16、MXFP8/BF16 全流程，并覆盖更大/奇数 EP 的语义。确认源码没有 world=8/32 的运行限制、manifest/die map 使用全局 rank。

这些检查不能验证真实 EP32 CCU 图的注册资源、跨机 EID、带宽或死锁。不要单机起 32 进程冒充 EP32，也不要把 `--ranks-per-node` 改成 4 伪造跨机路径。没有四台机器时，在报告中明确标记第 8 步待执行。

## 8. 四节点 EP32 验收

四台 A5、每台八卡，同代码提交与 CANN 环境；rank 分组为 0–7 / 8–15 / 16–23 / 24–31。分别设置 NODE_RANK=0/1/2/3，所有节点传完整相同的 32 项 dies。下面数组只适用于四台均验证了相同物理卡顺序的情况：

```bash
export NODE_RANK=0
export MASTER_ADDR=填写节点0可达地址
export MASTER_PORT=29500
export EP_DIES=0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1

timeout --kill-after=15s 1200s torchrun --nnodes=4 --nproc_per_node=8 \
  --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  test_distributed.py --group-size 8 --ranks-per-node 8 --dies "$EP_DIES" \
  --iterations 12 --dispatch-dtype mxfp8 --combine-dtype bf16 --direct-only
```

先全部 32 rank 基础数值通过，再启用多路径。各节点分别用自己的八项 dies 生成本地 manifest，按节点顺序汇总：

```bash
python3 merge_manifests.py node0.tsv node1.tsv node2.tsv node3.tsv --output ep32.tsv
```

四台放置相同的 ep32.tsv。上述命令移除 `--direct-only`，追加 `--manifest /绝对路径/ep32.tsv --enable-l1 --require-multipath`，再以 iterations=100、目标 H=5120 验证。BF16/BF16 重复，错误注入和高背景预算重复。需要 32×100 个逐轮 PASS、正确的分流阶段与 sequence、真实跨机首副本/返回的数据校验。

最后用相同四节点 torchrun 参数运行 `benchmark_fused.py --group-size 8 --ranks-per-node 8 ...`。实际 CCU 图资源和跨机时延必须现场确认；单机 EP8 通过不能替代本步。若跨机基础链路不是当前后端支持的 UB_CTP，保留失败诊断，不伪造跨机候选或静默回退到另一种通信实现。

## 结果回报

请提供 git SHA、CANN/driver/torch_npu 版本、物理卡及 die 顺序、每步命令与退出码、编译日志、EP8_DTYPE_SUITE_PASS、两个方向的 metrics/计划、100 轮逐 rank 计数、benchmark JSON 和 profiler trace。必须区分：编译通过、硬件数值通过、真实 alternate 路径通过、实测性能改善、真实 EP32 通过。
