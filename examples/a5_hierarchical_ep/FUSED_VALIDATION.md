# 融合版上机验证：yuanwen_dsk / CANN 9.3.0

**`feature/aiv-payload-pipeline` 分支请先按 [PAYLOAD_PIPELINE_VALIDATION.md](PAYLOAD_PIPELINE_VALIDATION.md) 第1–4步执行。不要按下方历史拉取命令切回旧分支；引用本文件 helper/错误注入用例时显式指定 vector 库。**

**matrix-comm-test-wip 的本轮优化请先按 MATRIX_VALIDATION.md 第1步拉取/编译，再执行本文件第2步及以后；不要切回本文件旧分支。该分支注册3个 profile，并新增 `self_copy=ccu_grouped self_overlap=1`，每次算子仍只启动1个。**

独立使用主功能分支时按 1–8 顺序执行。**本轮不要求 FP32 NPU 回归**，目标是 MXFP8 Dispatch / BF16 Combine，并以 BF16/BF16 排查量化以外的问题。旧版 100 轮 PASS 不能替代新版验证。以下命令在有卡机器的 `yuanwen_dsk` 容器内运行。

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

必须出现 `GLOBAL_PLAN_SUITE_PASS scope=physical_node`、`CHANNEL_PROTOCOL_PASS`、`COUNT_CACHE_PASS`、`PARALLEL_SUITE_PASS`、`STAGE_POLICY_PASS`、`CPU_SUITE PASS`、`ABI_CHECK PASS`、`BUILD PASS`；安装了 CPU torch 时还应有 `TORCH_BF16_ORACLE_PASS`。CPU 默认覆盖 BF16/BF16、MXFP8/BF16 与 EP32 语义。FP32 API 保留，只有主动设置 `HEP_TEST_LEGACY_FP32=1` 才增加其离线回归。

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
HEP_REGISTER_PASS ... kernels=2 ... shared_mapping_stable=1 ... notify_slots_used=4 address_error_mask=3 static_profiles=1 ordered_mmio=1
HEP_EXECUTION_PROFILE ... aiv_launches=1 ccu_launches=1 runtime_hccl_calls=0
HEP_ITER_PASS ...
HEP_DISTRIBUTED_PASS world=8 ...
```

现在每 rank 注册两个固定握手程序（FullCounts / CachedCombine），每次算子只启动一个；注册次数与 peer 数无关。若失败，记录失败的具体 API、rank、die、world、path 数；不要套用旧版“第 3 个 kernel 注册失败”的解释。

可另用现场已验证的设备可见性设置选择物理卡 0、4，并用 `--dies 0,1` 测不同本地 die。不能在物理卡 0、1 上仅改参数冒充这一测试。

### 2a. 第五个通知槽越界修复的短回归

若上一轮停在 `HcommCcuKernelRegister rc=1`、`GetLocCkeByIndex index[4] size[4]`，先按第 1、2 步重新编译及验证注册。然后在八卡完成以下短回归（每次独立启动进程），通过后再进入第 3a 步全档扫描：

```bash
set -euo pipefail
mkdir -p logs/notify_fix
for cores in 1 4; do
  for reuse in on off; do
    flags=()
    if [[ "$reuse" == off ]]; then flags=(--no-reuse-counts); fi
    timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
      --group-size 4 --dies "$DIE_MAP" --dispatch-dtype mxfp8 --combine-dtype bf16 \
      --dispatch-aiv "$cores" --combine-aiv "$cores" --iterations 100 "${flags[@]}" \
      2>&1 | tee "logs/notify_fix/aiv${cores}_${reuse}_100.log"
    timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
      --group-size 4 --dies "$DIE_MAP" --dispatch-dtype mxfp8 --combine-dtype bf16 \
      --dispatch-aiv "$cores" --combine-aiv "$cores" --inject combine_background "${flags[@]}" \
      2>&1 | tee "logs/notify_fix/aiv${cores}_${reuse}_error.log"
  done
done
```

要求每份正常日志有 800 条 `HEP_ITER_PASS`，sequence 最终为 700（on）/800（off）；错误注入打印 `HEP_EXPECTED_ERROR_PASS combine_background`，所有 rank 一致报错且正常退出，不出现 timeout。该用例在有效 Dispatch 后只给 rank 0 非法预算，用于确认错误控制仍然保留。槽 2 的地址/error 使用不同 bit 并一次等待 mask=3，不能只改 notifyNum，也不能删除错误等待。第 3a 步继续覆盖其他错误及核数，性能扫描必须等功能通过后执行。

### 2b. 已注册但流同步超时：先定位，不能按 PASS 行数猜阶段

`HEP_ITER_PASS` 在 Dispatch、Combine 和参考校验全部完成后才打印。0 条 PASS 不能证明首次 Dispatch 卡住。保留完整 traceback，并使用 `--trace-progress` 打印每 rank 的 `dispatch_enter/enqueued/complete`、`combine_enter/enqueued/complete`。

源码的 gate 对应关系如下；不要在 PayloadOnly 分支额外补 Signal：

| 模式 | AIV 发 gate | CCU 等 gate |
|---|---|---|
| FullCounts / ControlOnly | metadata 前一次；发布 payload 命令后再一次 | 阶段入口一次；metadata Done 后再一次 |
| PayloadOnly | 跳过 metadata；发布 payload 命令后一次 | 阶段入口一次；跳过 metadata 内的第二次等待 |

先在双卡 BF16、1/1 核、单轮、不启用可选路径的情况下运行，使用相同源码分别测默认复用和 `--no-reuse-counts`。下面命令可能按预期失败，单独保存日志与退出码，不与性能脚本混跑：

```bash
mkdir -p logs/wait_trace
set +e
set -o pipefail
env -u HEP_DEBUG_WAIT_POLLS timeout --kill-after=10s 90s \
  torchrun --standalone --nproc_per_node=2 test_distributed.py \
  --group-size 2 --dies 0,0 --dispatch-dtype bf16 --combine-dtype bf16 \
  --dispatch-aiv 1 --combine-aiv 1 --iterations 1 --direct-only --trace-progress \
  2>&1 | tee logs/wait_trace/normal_reuse_on.log
status=${PIPESTATUS[0]}; echo "normal_reuse_on exit=$status"
```

复制该命令追加 `--no-reuse-counts`，日志改为 `normal_reuse_off.log`。如果都是 Dispatch 后第一次同步失败，问题尚未进入 Combine，不能归因于缓存返回阶段。

进一步启用有界等待与 CCU 进度快照：

```bash
HEP_DEBUG_WAIT_POLLS=100000 timeout --kill-after=10s 90s \
  torchrun --standalone --nproc_per_node=2 test_distributed.py \
  --group-size 2 --dies 0,0 --dispatch-dtype bf16 --combine-dtype bf16 \
  --dispatch-aiv 1 --combine-aiv 1 --iterations 1 --direct-only --trace-progress \
  2>&1 | tee logs/wait_trace/debug_reuse_on.log
status=${PIPESTATUS[0]}; echo "debug_reuse_on exit=$status"
```

同样追加 `--no-reuse-counts` 跑独立进程，保存 `debug_reuse_off.log`。所有 rank 必须设置相同的 HEP_DEBUG_WAIT_POLLS；初始化会校验。该值是轮询次数，不是时间，过小可能截断正常运行。若得到快照，再用 1000000 次复核是否持续停在同一点；不要把人为轮询耗尽当作已证明的硬件死锁。

诊断模式仅在注册时额外加入 CCU 进度写入，并使用两个独立的 debug XN。AIV 等待耗尽后保存快照并退出，Host 优先读取快照，避免先等待已阻塞的 CCU stream。预期输出 `HEP_WAIT_TRACE`，字段含：

- `aiv_phase`：0 首副本、1 展开、2 汇集、3 返回；`command`：0 FullCounts、1 ControlOnly、2 PayloadOnly。
- `expected` / `done`：AIV 正等待的 epoch / 观察到的 Done；`seen_epoch`：CCU 最近收到 gate 后读到的 epoch。
- `ccu_phase`：该算子内的第 0/1 阶段；`ccu_step` 见下表；`peer=4294967295` 表示非 peer 专属步骤。

| ccu_step | 最近发出的进度标记 |
|---|---|
| 0 | 尚无有效 CCU 标记，不能单凭此值区分未调度与不可见 |
| 1 / 2 / 3 | 程序开始 / 等阶段首 gate / 首 gate 已收到 |
| 4 | 等 peer ready |
| 5 / 6 / 7 | 发 metadata Write / 等本地 Write 完成 / 等 peer metadata 完成 |
| 8 / 9 / 10 | 发布 metadata Done / 等 payload gate / payload gate 已收到 |
| 11 / 12 | 发地址和错误变量 / 等 peer 的组合 mask=3 |
| 13 / 14 / 15 | 发 payload / 等本地 payload 完成 / 等 peer payload 完成 |
| 16 | 即将发布本阶段 payload Done |

快照是诊断采样，并非原子执行轨迹；应合并所有 rank 的阶段、peer 和多次复测判断。若仍只有 507046、没有 `HEP_WAIT_TRACE`，保留完整日志，不声称定位完成：可能尚未进入 Await、AIV 无法退出、读取诊断失败或预算仍过长。

发生诊断超时后不调用 close、不继续复用 communicator；结束该组进程后再启动下一例，外层 timeout 负责兜底。这不是错误恢复机制。诊断改变时序，**性能测试必须 unset HEP_DEBUG_WAIT_POLLS 并关闭 --trace-progress**。双卡定位后再扩到八卡，按实际 dies 重复；功能通过后再继续第 2a/3a 步。

### 2c. 固定握手程序版本的现场复测

`c385e2c` 已取得稳定 step 4 / step 12 快照，不必继续补齐旧版本被占卡打断的 1M/no-reuse 用例。拉取本轮更新后按第 1 步原地重编译，确认注册标记 `kernels=2 ... static_profiles=1`。这不是每次下发两个 CCU：Dispatch 启动 FullCounts，Combine 按配置启动 CachedCombine 或 FullCounts，各一次。

卡空闲时，先重复第 2b 步的双卡 BF16、1/1 核、单轮、direct-only、正常/诊断命令：

1. 正常模式先跑复用开、关，保存 Host progress 和退出码。
2. 若仍超时，再运行 100K 的诊断模式；若取得快照，用 1M 复核，并收集两个 rank 的完整日志。
3. 如果单轮通过，关闭诊断，在双卡两种复用模式各跑 100 轮，再扩展到第 2 步 EP8、第 2a 步错误传播/100 轮、第 3a 步目标 dtype 与核数档位。通过前不做性能测试。

在固定握手的 Dispatch 中，metadata ready、写入、双方完成、Done、payload gate 是无条件顺序；入口不读取 command XN 来跳过 metadata。若仍有 rank 0 step 4、rank 1 step 12 且 seen_epoch=1 的组合，不能直接解释为普通 ready 丢失，应继续核查实际执行、XN 可见性/映射及通知；不要增加 gate、改变 mask 或随意延长超时来掩盖现象。

新版本保留四通知槽、组合 mask=3、计数缓存校验和错误传播。CPU/编译通过不等于现场超时已解决。第 2b 的 `command` 字段仍是 AIV 当前发布值，`ccu_phase/step/seen_epoch` 是采样；完整解释要结合所有 rank 及正在执行的固定程序。

### 2d. 逐项寄存器发布与本地连续握手验证

适用于 `71fbf55` 的异常快照：AIV phase=0/expected=2，CCU phase=1/step=2/seen_epoch=1。FullCounts 的 phase=1/step=2 应等待第三个 gate，不是第二个；先核查本地 XN/CKE 连续握手，不继续扩到 EP8 或性能扫描。

拉取本轮更新，按第 1 步在 CANN 9.3.0 原地重编译。注册标记新增 `ordered_mmio=1`，表示恢复旧 EP8 的逐个 XN/CKE 写前/写后刷新，不代表硬件验证已通过。

先跑不含 peer 通信的执行探针（初始化仍是正常双卡 communicator/catalog）：

```bash
mkdir -p logs/ordered_mmio
set -o pipefail
HEP_DEBUG_WAIT_POLLS=1000000 timeout --kill-after=10s 120s \
  torchrun --standalone --nproc_per_node=2 test_distributed.py \
  --group-size 2 --dies 0,0 --dispatch-dtype bf16 --combine-dtype bf16 \
  --dispatch-aiv 1 --combine-aiv 1 --mailbox-probe-rounds 4 \
  2>&1 | tee logs/ordered_mmio/mailbox4.log
```

必须两个 rank 都有 `HEP_MAILBOX_PROBE_PASS`，`completed=sequence=4`，`sent=echo`，以及 rank 0 的 `HEP_MAILBOX_SUITE_PASS world=2 rounds=4 peer_payload=0`。通过后在独立进程把 rounds 改成 64，日志改为 mailbox64.log，同样检查 completed/sequence=64。

探针的状态布局与普通运行共用八项 ABI：error / echo / sent / completed / phase / relayBytes / relayFlows / sequence。失败时回报 `probe_status`、全部 `HEP_WAIT_TRACE` 及退出码。探针诊断中 step=17 表示等本地 gate，step=18 表示已收到 gate、准备回显并发布 Done；`peer` 字段在这两个 step 下表示探针轮号，不是真实 peer。阶段字段为 0。只打印部分 rank PASS 不算套件通过。

然后在全新进程执行第 2b 的普通双卡 BF16 单轮，分别复用开/关，必须 unset HEP_DEBUG_WAIT_POLLS；若仍失败，再按第 2b 收集诊断快照。不要把本地探针 PASS 当作 peer 协议通过。

- 本地探针失败：优先调查连续 XN/CKE 发布、Done 读取、映射与执行，暂不追查跨卡 ready。
- 本地探针通过但 Dispatch 失败：提交两类日志，继续定位实际 metadata/payload 或多 peer 控制路径。
- 双卡单轮通过：继续第 2c 的双卡 100 轮，再执行 EP8 的第 2a/3a。不要跳过 BF16/MXFP8 及计数开关。

每个失败用例必须结束该组进程，不 close 或复用失败 handle；诊断预算不是硬件时限。外层 timeout 用于兜底，退出码 124 仍是失败，不能被 tee 或最后一条 echo 的 0 覆盖。该修正增加了标量缓存维护次数，性能收益必须在正确性通过后重新测量。

## 3. 目标 dtype 完整功能与 100 轮复用

```bash
bash run_ep8_dtypes.sh --dies "$DIE_MAP"
```

该脚本仅执行：

- MXFP8/BF16 和 BF16/BF16：group-size=1/8/4/2；非法 rank、容量不足的全 rank 错误传播；
- 两种 dtype 各自 100 轮 handle 复用，spread/hot/local 流量交替；
- H=5120、K=6 的目标宽度；
- MXFP8 预量化输入，H=65 的尾部 scale 和 H=5120；默认 MXFP8 用官方 device quantization。

要求最终 `EP8_DTYPE_SUITE_PASS`。每份 100 轮日志应有 800 个 `HEP_ITER_PASS`，每 rank 的 epoch 为 0..99。默认 sequence 是每轮 Dispatch +4、Combine +3；第 100 轮最终为 700。使用 `--no-reuse-counts` 时 Combine +4，最终为 800；两种模式都应有 800 条逐 rank PASS。不要用旧版 2800 当判据。

测试逐字节比较 FP8 payload、E8M0 scale 和 expert ID 的对应关系；BF16 Combine 与独立分层舍入参考比较，容差 rtol=0.008、atol=0.015625。参考生成和 Gloo 交换只属于测试，不参与算子 planning。

设备 metrics 必须满足：

| | Dispatch | Combine |
|---|---|---|
| `plan_calls` | 1 | 1 |
| `plan_phase`（0 起始） | 1 | 2 |
| `metadata_rounds` / `payload_rounds` | 2 / 2 | 1 / 2（关闭复用为 2 / 2） |
| `count_rounds` / `control_rounds` | 2 / 0 | 0 / 1（关闭复用为 2 / 0） |
| `cached_phases` | 0 | 2（关闭复用为 0） |
| `aiv_blocks` | `--dispatch-aiv` | `--combine-aiv` |
| 可以非零的 `relay_bytes[4]` | 仅 index 1 | 仅 index 2 |

测试已有这些断言。group-size=1 没有非 self 的节点内分发/汇集，因此不要求产生 alternate 流量；脚本会为此项移除 `--require-multipath`。EP8 逻辑分组不是物理 EP32 跨机证明。

## 3a. 计数复用与 AIV 档位正确性

```bash
bash run_ep8_aiv.sh --dies "$DIE_MAP"
```

默认遍历 1/2/4/8/16 核，MXFP8/BF16 与 BF16/BF16，计数复用开/关，H=65/5120；每项六轮交替路由。每档另测非法 rank、容量不足和 Combine 单 rank 非法背景预算的全 rank 错误传播。要求 `EP8_AIV_SUITE_PASS`。最后一种错误发生在有效 Dispatch 之后，用于检查缓存模式仍交换最新控制信息。CPU `COUNT_CACHE_PASS` 另覆盖代际不符和计数不符。

可先用 `AIV_TIERS="1 4 8" bash run_ep8_aiv.sh --dies "$DIE_MAP"` 缩短试跑，但完整验收保留全部档位。脚本控制 dtype、宽度、迭代数和核数，不再额外传这些选项。某档超过实际 Vector 核数应明确报错，不静默缩减。

验证独立配置和长轮次：

```bash
bash run_ep8_dtypes.sh --dies "$DIE_MAP" --dispatch-aiv 4 --combine-aiv 8
bash run_ep8_dtypes.sh --dies "$DIE_MAP" --dispatch-aiv 4 --combine-aiv 8 --no-reuse-counts
```

日志应显示两方向实际 `aiv_blocks`、计数/控制轮次、缓存阶段和 sequence 与上表一致。`metadata_sent_bytes` 只计发往其他 rank 的 metadata payload，不含地址/通知握手：EP32 每 rank 的 Dispatch 为 19840B；Combine 缓存模式为 1984B，关闭复用为 19840B。复用的是记录数量，偏移按 BF16 Combine 重新计算；helper 和 L1 预算每次重新规划。

## 4. 真正的 direct + helper / L1 与预算验证

从当前机器生成 EID 目录，禁止复制其他机器的标识：

```bash
python3 prepare_manifest.py --devices 0,1,2,3,4,5,6,7 --dies "$DIE_MAP" \
  --output-dir logs/topology_ep8

timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 8 --dies "$DIE_MAP" --manifest logs/topology_ep8/peer_plan.tsv \
  --pattern pair --require-multipath --require-no-l1 --iterations 100 --tokens 8 --width 5120 \
  --dispatch-dtype mxfp8 --combine-dtype bf16
```

本命令使用 `pair`：仅源rank0的token发往rank1，其他rank仅self工作，使helper两跳有空闲链路；Combine方向为1→0。默认cycle/tokens=8不适合作为helper必须分流的测试，原因见第4c节。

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

### 4a. 本组首副本修正后的 hot / L1 回归

旧版 hot 零分流来自阶段错位：本组首副本也选 rank 0，跨卡流量落在 direct-only 的 Dispatch 阶段 1 / Combine 阶段 2。修正后本组首副本留在源 rank，EP8/group-size=8 的跨卡流量进入已有多路径阶段。先按第 1 步重编译（新增 `HOT_PATH_PASS`，CPU 覆盖 EP8/EP32、两种 dtype、L1 背景预算及 direct 对照），再执行本节。无需重复已通过的本地 mailbox 探针。

先只启用 L1，不传 helper manifest，避免把 helper 分流当作 L1 证据：

```bash
for dtype in bf16 mxfp8; do
  timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 8 --dies "$DIE_MAP" --pattern hot --enable-l1 --require-multipath \
    --iterations 100 --tokens 256 --width 5120 --dispatch-dtype "$dtype" --combine-dtype bf16
done
```

必须两个方向都有非零 alternate；`dispatch_plan` 中 `1..7 → 0`、`combine_plan` 中 `0 → 1..7` 有 kind=2/alternate_bytes>0，且数值、FP8 scale、100 轮 sequence 检查通过。不要求七条流全部分流，也不要求两个方向分流条数相同。首副本/返回阶段仍没有 alternate。保存每 rank 的 metrics 和计划。

分别在独立进程重跑上面命令的三种对照：①追加 `--no-reuse-counts`；②去掉 `--require-multipath`、追加 `--direct-only`；③去掉 `--require-multipath`、追加 `--background-bytes 1073741824 --require-no-l1`。后两项要求 alternate=0，三项均须数值通过。然后按第 3a 做核数回归（其循环含 hot），再按第 6/6a 做性能。

hot 性能用第 6 步命令加 `--pattern hot --tokens 256`，保留 `--enable-l1 --require-multipath`，先不传 manifest；分别测 8/64/256 tokens。direct 与 multipath 必须使用同一份修正后的代码，且关闭诊断。先确认 L1 确实被选，再比较 Dispatch/Combine/pair；不能把首副本布局变化的收益全部算成多路径收益。若有分流仍无净收益，保留负结果并看 profiler，而非再次解释成 EP8 不支持 L1。

本节针对物理单节点、group-size=8；group-size<8 的跨逻辑组首副本仍走基础路径。EP32 CPU 通过仅验证本组/远端组规则和数值，真实跨机仍待第 8 步。

### 4b. 本机完整计划与固定 50% 候选比较

本次更新按第 1 步编译、第 2 步短功能回归，再运行本节。`HEP_EXECUTION_PROFILE` 应有 `node_global_target_planner=1`。CPU 新增 EP8/16/32/64/128 的双向规划、字节守恒、同机一致性、固定跨机负载、背景竞争和整计划回退检查；这不是多机硬件验证。

复用第 4 步的 L1 命令及第 5 步 direct 对照；先不传 helper manifest，BF16/BF16 和 MXFP8/BF16 各测。默认 spread/hot/local 都做数值回归，但 **hot 不再要求性能收益**，无需为 hot 独立成员口映射继续投入调试。第 4a 的 100 轮可用作压力回归，不是本版性能门槛。

`test_distributed.py` 已在计时外自动校验：

- 同机各 rank 的 `model_peak_before/after`、`half_split_peak`、`selected_policy` 和节点分流数一致。
- 采用分流时 `after < before`，且 `after <= half_split_peak`；拒绝时全 direct、`after == before`。
- 本机各 rank 实际发布的分流行数之和等于 `node_alternate_flows`，不能将后者再累加。
- `selected_policy` 为 0/1/2，分别表示 direct/固定半分/动态目标；固定候选按实际目录首个合法 alternate，非模拟器独立端口映射。

无背景、仅一个共享 L1 TX/RX、七条等量 hot 流的 CPU 模型中，新版每流分出 1/8、本机峰值下降 12.5%；该值只解释模型回归，不能作为硬件吞吐或端到端收益指标。大背景下允许全部 direct。`plan_calls=1` 表示执行过评估，不等于接受了分流。

完成正确性后执行第 6/6a，先以 spread 为主。保留原始样本及模型指标；若模型下降而实测无收益，检查实际聚合端点带宽、AIV 数据处理/规划和同步开销，不为获得正数修改端口容量。`benchmark_fused.py` 的 `node_plans` 是最终 Combine 的模型快照；两个方向分别用功能测试的 `dispatch_metrics/combine_metrics` 验证。新增 `combine_direct_bytes/combine_alternate_bytes`，避免把 direct 基线的 `alternate_flows=0` 误读为“没有 direct 数据”。

### 4c. helper零分流：区分负载与planner回退

现场报告b687160的helper用例零分流，L1正常。服务器CPU按第4节旧命令的 `world=8/group-size=8/tokens=8/topk=6` 复现：

- spread：每个源rank的8个token各命中3个不同目的rank，循环后每条非self直连边恰好3条记录；56条边都处于相同峰值。helper需要两条已有L0边，不能用相同容量减少全机最大值。任何正分流还会增加总L0链路字节。
- hot：7条入rank0的边（Combine为7条出rank0）都等量，helper最终仍占用其中一条，峰值无法严格下降。
- local：没有跨卡payload。

因此这组cycle负载合法选择direct，不能同时要求helper分流。L1候选占用另一组TX/RX资源，能够分流并不与上述结论矛盾。这里是当前资源模型下的结论，不假设未知物理端口有额外带宽。

CPU对比5b3ce60与b687160，同拓扑/流量下输出一致：tokens=8的spread/hot/local都零helper；tokens=4的spread可分流；新增pair用例在Dispatch和Combine都可分流。完整helper目录正确禁用compact，`PlanConfigured`与reference的统计和choices逐项相同。现场已更正：历史1088条分流来自 **4f3cadc**，不是5b3ce60。4f3cadc本组首副本放在第一个命中的专家rank，后来27a5f75改为留在源rank。因此相同tokens/pattern命令进入多路径阶段的矩阵不同：旧spread每个primary只向后两个rank各发8条，只有16条非self边有流量，剩余边可供helper使用；当前spread每条非self边都发3条。历史1088=34个spread轮次×16条分流×2方向。已在服务器Docker分别编译4f3cadc与当前core，对相同helper目录进行交叉复现：

| 多路径阶段布局 | 4f3cadc planner | 当前planner |
| --- | ---: | ---: |
| first-expert首副本 | Dispatch544 + Combine544 | Dispatch544 + Combine544 |
| source首副本 | 0 + 0 | 0 + 0 |

这直接复现历史1088，说明此用例变化来自首副本布局，不能当作compact回归的证据。CPU回归新增 `HELPER_LAYOUT_HISTORY_PASS`。

`node_ranks=0`在旧日志中来自compact拓扑被拒绝时返回空结构，**不是物理节点识别为0卡**。本版日志按真实nodes配置打印node_ranks=8，另列 `compact_cached_ranks=0` 表示未建立快速路径缓存。reference不依赖该缓存。

注意：单凭before==after，只能说明此次规划没有接受改进，不能证明一般图不存在更优解。本用例“不可能严格降低”的判断还依赖上面的均匀边负载/目的端切面与等容量模型。

**补跑步骤：**

1. 第1步编译，新增 `HELPER_FALLBACK_PASS exact_reference=1 saturated_direct=1 pair_bidirectional=1`。这是CPU证据。
2. 第4节helper命令已改为 `--pattern pair --require-multipath --require-no-l1`。先用iterations=6，随后100轮；分别跑MXFP8/BF16和BF16/BF16。不得加 `--enable-l1`，必须使用当前机器生成的合法manifest。
3. 要求初始化 `HEP_PLANNER_PROFILE compact_l1=0 solver=reference`；数值正确，两个方向都有kind=1、非零alternate，且有正direct字节。pair在当前等容量完整目录模型中预计50/50，模型after为before的一半；保存两个方向的metrics/plan，不能仅报汇总条数。100轮、复用开时sequence=700。
4. 负对照：同一helper命令改为 `--pattern cycle --iterations 6`，去掉 `--require-multipath`，追加 **`--require-no-alternate`**，保留tokens=8。要求数值正确、planner仍运行、两方向零分流，不把这一用例称为多路径成功。脚本会断言零分流。
5. 都通过后继续第5步direct对照，再继续需要的第6步性能。4c是路径功能验证，不用pair替换真实负载的性能分布，不以构造有收益的流量掩盖实际负收益。

如果pair仍为零，保存完整命令、实际SHA、manifest及其SHA、所有rank的 `HEP_PLANNER_PROFILE`、`dispatch_metrics/combine_metrics` 和实际发布计划。届时才继续检查目录缺失、拓扑回退和设备执行；不要通过强制选helper或放松全机峰值条件获得PASS。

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

随后对 BF16/BF16 重复；tokens 至少覆盖 8、64、256，性能优先覆盖 spread，hot/local 可作可选对照。hot 不要求正收益；local 没有跨卡 payload，去掉 `--require-multipath`。L1 高背景预算场景也应去掉此要求。

输出每轮最慢 rank 的 Dispatch、Combine、两者合计的 ACL event 时间，以及 Host enqueue+同步的 wall time，汇总 P50/P90/mean。`latency_reduction_pct` 大于 0 才表示缩短，负值必须原样保留。零 alternate 不能称作多路径性能测试成功。

ACL events 由 C API 直接记录在 AIV caller stream 上，最终 AIV 已等待 CCU 完成；不使用异步 torch 事件队列插入错误的位置。原始每 rank 样本保存到 JSON。主机参考校验、分配、初始化、MX quant 和真实专家 GEMM 不在计时区间。该微基准使用合成 BF16 专家输出，不代表完整 MoE 或模型时延。

另用现场 `msprof` 对低迭代次数的微基准采样，确认每个 C API 算子实际为一个 DispatchKernel/CombineKernel 加一个 CCU 执行，热路径没有 HCCL AllGather、逐 peer SubmitKernel/WaitKernel。不要仅凭 `HEP_EXECUTION_PROFILE` 静态标记宣称 trace 已验证。不同 profiler 版本的启动方式以现场工具为准。

比较 MoonEP/原生算子时，必须固定路由、dtype、scale、容量、权重、归并精度规则及计时边界。测试框架里的 CPU reference 与 Gloo 不计入算子时间。报告模拟收益与实测收益时分开列出；单核描述符准备、Dispatch 两轮计数及多核/阶段屏障仍可能主导时延；旧 scalar 构建还包含逐字节复制/逐元素归并。

## 6a. 计数开关与 AIV 核数性能对照

第 3a 步通过后，在同一路由、负载和拓扑上运行：

```bash
bash benchmark_aiv_sweep.sh --dies "$DIE_MAP" --group-size 8 \
  --tokens 64 --width 5120 --topk 6 --pattern spread \
  --manifest logs/topology_ep8/peer_plan.tsv --enable-l1 --require-multipath \
  --warmup 10 --iterations 100
```

默认两种 dtype、1/2/4/8/16 核对称配置、计数复用开/关，每项各自执行 direct/multipath ABBA。默认创建独立日志目录，保留 JSON、日志及 `summary.csv`；必须看到 `HEP_AIV_BENCH_COMPLETE`。可用 `AIV_TIERS="1 4 8" DISPATCH_DTYPES=mxfp8` 缩短试跑。不要将不同 tokens/pattern/topology 的结果放在同一 LOG_DIR。

CSV 分别比较：同 policy/计数模式的 1 核基线（`aiv1_pair_reduction_pct`）、同核数/policy 的关闭计数复用基线（`reuse_combine_reduction_pct`）、同核数/计数模式的 direct 基线（`multipath_pair_reduction_pct`）。数值为 ABBA 两次 P50 的均值所算的降幅，负数原样保留；缺少基线留空。三列不能直接相加。

tokens=8/64/256 分别运行独立目录，性能先测 spread，hot/local 为可选对照；EP8/group-size=8 的 hot 应先通过第 4a 并要求 alternate，local 或高背景预算不强制 alternate。先从对称扫描选候选档，再用 `benchmark_fused.py --dispatch-aiv 4 --combine-aiv 8 ... --output ...` 等独立配置微调，不能仅用单个负载选全局默认值。结合 msprof 检查实际 block 数和同步开销；更多核可能反而变慢。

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

上述 EP32 功能测试还应追加 `--dispatch-aiv 4 --combine-aiv 8`，并与 `--no-reuse-counts` 对照。核数不改变 EP size。

最后用相同四节点 torchrun 参数运行 `benchmark_fused.py --group-size 8 --ranks-per-node 8 ...`。实际 CCU 图资源和跨机时延必须现场确认；单机 EP8 通过不能替代本步。若跨机基础链路不是当前后端支持的 UB_CTP，保留失败诊断，不伪造跨机候选或静默回退到另一种通信实现。

## 结果回报

请提供 git SHA、CANN/driver/torch_npu 版本、物理卡及 die 顺序、每步命令与退出码、编译日志、EP8_DTYPE_SUITE_PASS、两个方向的 metrics/计划、100 轮逐 rank 计数、benchmark JSON 和 profiler trace。必须区分：编译通过、硬件数值通过、真实 alternate 路径通过、实测性能改善、真实 EP32 通过。
