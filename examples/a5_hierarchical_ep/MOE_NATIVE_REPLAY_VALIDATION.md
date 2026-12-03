# 真实路由的原生 vLLM Ascend / HEP 算子级对比

使用 `feature/aiv-payload-pipeline`，入口 **`benchmark_moe_replay.py`**。
本流程替代此次任务中的 `real_moe_suite.py` 和旧合成 `benchmark_moe_baselines.py`：
一个 dtype 启动一次 torchrun；每个 rank 只创建一个 HEP runtime、注册三个 CCU profile，
在全部真实调用间复用通信上下文、arena 和 HEP 原始收发缓冲区。native HCCL group 和 dispatcher 也复用。
不是纯通信微基准，也不把未经统计的初始化墙钟当成单次算子时间。

## 对等语义与自动选择

固定边界：**BF16 hidden + 真实 top-k + 同一组合成权重 → 按专家排列的 payload/scales/counts → 按原 token 顺序的加权 BF16 输出**。
原生分支调用实验机已安装 vLLM Ascend 的 `token_dispatch` / `token_combine`，不替换为手写 AllToAll。
HEP 分支计入达到相同接口所需的量化、专家排序、逆排序和 host/C API 桥接同步。
统计、pack、fanout、传输、专家复制、归并均在各自实现中完整执行。

- **计入**：上述操作的调用链，MXFP8 输入量化，必要的 counts/metadata 通信；MC2 的 uniform prefill padding/有效 mask（若被选择）。
- **不计入**：router/top-k 生成、专家 GEMM、模型其他层、初始化、输入构造、正确性 oracle。
- 原生专家处理次序可与 HEP 不同，输出必须同属相同专家并保留全部记录；Combine 接收相应排列的专家结果。
- 激活、权重、专家结果是合成数据；f3long 的 token 数、六个专家选择及源位置是真实数据。
  所有真实 rank，包括零 token rank，都参与。有效路由不做截断或补齐。
- 默认 MXFP8 profile 是 **`W4A8MXFP`**，对应已审阅源码的
  `AscendW4A8MXFPDSDynamicFusedMoEMethod`（DS original W4A8 MXFP）。只比较分发/归并，不加载 FP4 权重或测 GEMM。
  BF16 是精度对照 profile，不能称作量化模型的默认路径。
- 保留 `--native-quant-type W8A8MXFP` 显式对照，但不能混合精度口径：原生 MC2 对此类型默认 Combine `comm_quant_mode=4`，
  与 HEP BF16 通信不同，脚本报 `NATIVE_PRECISION_NOT_COMPARABLE`，不偷偷关闭原生量化或强制 AllToAllV。
  已审阅的 W4A8MXFP MC2 Combine 为 mode=0；运行时仍检查真实 kwargs。

自动选择使用安装源码中的 A5 `_select_capacity_and_world_size_moe_comm_method`，并与 CPU 源码审计结果核对。
实验配置明确为 **TP=1、PP=1、EP=world、无 LoRA、无 EPLB、非 fused MC2、eager**。
按各 rank **最大实际 token 数**选择，不能用矩阵行和（专家记录数）、总 token 或字节数判断。

已审阅版本 `56debc194` 的 TP1 MC2 上限为 512。
这份 EP8 数据的最大 rank token 数范围是 **923～3151，259/259 次都会选择 AllToAllV**，
因此无需猜测实际 MC2 capacity：无论它在上限内取什么值，这份输入都超过它。
若其他输入/EP 扩展出现 `max_tokens <= limit`，必须提供实际模型运行时的 `--mc2-capacity`；脚本拒绝猜测。
MC2 分支复用原生 dispatcher 方法，显式绑定 communicator/capacity，按 uniform prefill 用 mask 屏蔽 padding 并恢复真实输出长度。
硬件策略不符、启用 FUSED_MC2（含 GEMM）或源码接口变化时拒绝冒充同语义对比。
本结果不代表任意部署配置下的自动选择；实际部署的 TP/PP、fused、量化 profile 不同时需要另行匹配。

## 1. 更新、编译、原生源码和路由审计

先保留本地修改，在干净分支上更新：

```bash
git fetch origin +refs/heads/feature/aiv-payload-pipeline:refs/remotes/origin/feature/aiv-payload-pipeline
git switch feature/aiv-payload-pipeline
git merge --ff-only origin/feature/aiv-payload-pipeline
git rev-parse HEAD
cd examples/a5_hierarchical_ep
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh
mkdir -p logs/moe_native_replay
BUILD_DIR="$PWD/build_vector" HEP_PAYLOAD_IMPL=vector bash build.sh 2>&1 | tee logs/moe_native_replay/build.log
VLLM_ASCEND_ROOT=$(python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent.parent)')
python3 audit_moe_replay.py --vllm-root "$VLLM_ASCEND_ROOT" --output logs/moe_native_replay/selection_audit.json
python3 test_native_selector_source.py "$VLLM_ASCEND_ROOT"
python3 real_moe_routes.py
python3 native_replay_runtime.py 2>&1 | tee logs/moe_native_replay/runtime_preflight.log
```

使用 yuanwen_dsk **CANN 9.3.0**，不降级、不混头文件。
需 `BUILD PASS`、`RAGGED_MOE_CPU_PASS`、`MOE_REPLAY_SELECTION_PASS`（`ALLTOALL:259`）、
`NATIVE_SELECTOR_SOURCE_PASS`、`REAL_MOE_ROUTES_PASS matrix_checks=777`。
最后的单进程预检必须输出 **`NATIVE_REPLAY_RUNTIME_PASS`**：它在已安装的 vLLM/Ascend
环境中创建真正的 `VllmConfig`，进入 current-config context，调用
`init_ascend_config(vllm_config)`，再读取 singleton、硬件策略和 MX scale 算法，
导入真实 dispatcher 并构造 BF16/W4A8MXFP 参数。与正式回放共用初始化函数；
不创建分布式组、不注册 CCU、不分配测试张量、不执行 Dispatch/Combine。
后端导入仍可能探测设备，因此应在实验容器及正常驱动环境下执行。
`set_current_vllm_config` 本身不会初始化 Ascend singleton；不要改为读环境变量、
伪造配置或 `--skip-native` 绕过。预检失败时保留完整 traceback，停止第 2 步。
编译中的 `NATIVE_RUNTIME_LIFETIME_CPU_PASS` 只用替身检查初始化顺序及错误传播，
**不能替代这个安装环境预检，更不能代表上卡通过**。
数据归档已在仓库，不寻找外部路径。源码/CPU 检查不代表 NPU 执行通过。
如果实验机不是审阅的 dataclass dispatcher ABI，保留路径、版本和 traceback，不用 mock 代替原生实现。

## 2. EP8 冒烟：同进程跨调用、跨策略复用

保持已验证的 HCCL NIC/IP，8 卡空闲；不要带 helper manifest，使用纯 L1 快速 planner。
此测试依赖已通过的向量化 HEP 正确性；新的 oracle 还会分别检查原生/HEP 的字节、scale、专家记录与加权输出。

```bash
unset HEP_SINGLE_GROUP # 本节默认两阶段；一阶段见第2e步
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset HEP_REFERENCE_PLANNER HEP_COMPACT64_PLANNER HEP_PROFILE_PLAN HEP_DEBUG_WAIT_POLLS HEP_DEBUG_CCU_BUILD
for dtype in bf16 mxfp8; do
  torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
    --steps 0 243 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
    --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 4 --combine-aiv 4 \
    --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 2 --iterations 3 \
    --output-dir "logs/moe_native_replay/smoke_${dtype}"
done
```

顺序刻意为 **含空 rank 的小调用 → 满负载 → 再回小调用**，检验形状、计数缓存和上下文复用。
每个调用按 `native / direct / multipath / multipath / direct / native` 六轮运行，
对称顺序同时覆盖原生基线和 direct/multipath；不再为每轮重新注册。

检查：

- 每个 dtype 只有一次 `MOE_REPLAY_INITIALIZED`，`contexts_per_rank=1`；每 rank 一次 `HEP_CREATE_PASS`，三个 CCU profiles。
- 每 rank 先有 `MOE_REPLAY_NATIVE_CONFIG`，显示 `enable_fused_mc2=0`、`dynamic_mx_quant_scale_alg=0`；
  配置源码 SHA 与初始化结果写入 `selection.json` 的 identity，并参与续跑签名。
- 每 rank 每调用 6 条 `MOE_REPLAY_ROUND_PASS`；三个调用都通过，最后 `MOE_REPLAY_SUITE_PASS`。
- HEP sequence 跨调用单调递增：本命令每调用 `4 × (2+2+3) × 7 = 196`，结束依次 **196、392、588**。
  native 轮不推进 HEP sequence。不能在换输入时归零或复用旧计数。
- `selection.json` 每个调用选择 ALLTOALL；`HEP_PAYLOAD_PROFILE impl=vector`；保留 planner profile 和核数。
- 输出 `summary.json` 为 COMPLETE、3 个调用；实际 token 数保留为 `[0,0,0,0,0,927,926,0]` 等，不补假 token。
- 各实现第一次/最后一次 dispatch 与 combine 都在计时外通过独立 oracle。
  每轮额外一对依赖源 token 和专家 ID 的非平凡正负输出数值检查，采样 33 列并报告误差；
  使用 BF16 部分和舍入界 `max(1e-4, 4/256 × sum(abs(weighted inputs)))`，不把中间舍入差异宣称为逐位一致。零分流属于合法结果，不强制制造分流。

失败时停止，保留 SHA、具体原生 API/HEP API、rank、日志和卡占用。不绕过原生零 token、量化或布局错误。

## 2a. 定位 HEP 相对原生的数量级差距（新增，先于全量性能）

8c50508 的实测已确认 vector、4 AIV 和 register32 planner 生效，但 idx243 BF16
direct Combine 约 51.47 ms，native 约 1.23 ms。direct 本身很慢，不能归因于多路径规划。
源码中的候选瓶颈包括：core 0 串行分组/链表/索引操作、细粒度向量归并与事件同步、
阶段屏障，以及 HEP 适配层排序/逆排序/桥接。尚无分阶段硬件证据，不能宣称已确定主因。

更新后先执行第 1 步和第 2 步，确保默认关闭插桩时仍正确；再跑下列诊断。
沿用第 2 步 NIC/IP 和 8 卡可见性，在干净卡上先测 BF16。当前不跑第 3 步全量性能。

```bash
torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
  --steps 243 0 --dtype bf16 --native-quant-type W4A8MXFP \
  --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 4 --combine-aiv 4 \
  --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 1 --iterations 3 \
  --diagnose-stages --output-dir logs/moe_native_replay/diag_bf16_aiv4
python3 moe_stage_timing.py logs/moe_native_replay/diag_bf16_aiv4/step_*.json \
  --output logs/moe_native_replay/diag_bf16_aiv4/stages.json
```

要求 `MOE_REPLAY_SUITE_PASS`、`MOE_STAGE_DIAGNOSTIC_PASS`。每个 HEP round/rank
保留 3 组 `stage_samples`，每组独立保存本次 Dispatch 与 Combine 的每核时间戳和适配层记录。
此开关自动启用 `HEP_PROFILE_STAGES=1`，默认关闭，不增加 CCU kernel、gate 或 metadata 轮次。
插桩会在边界排空管线，增加事件与同步，可能影响重叠；结果 `timing_mode=diagnostic_instrumented`，
summary 的 `comparisons` 故意为空，**不能把诊断总耗时当成收益结果**。

阶段含义（`stages.json` 的每个 `cores[i]`）：

| 区间 | Dispatch | Combine |
| --- | --- | --- |
| prepare_primary | core 0 构建首副本描述符 | core 0 清索引、按 token 分组、构建首轮归并链表 |
| payload_primary | 多核复制首副本 payload | 多核加权归并为首轮 wire payload |
| prepare_secondary | core 0 构建 fanout 描述符 | core 0 清索引、构建返回阶段分组 |
| payload_secondary | 多核 fanout 复制 | 多核归并返回阶段 wire payload |
| prepare_output | core 0 构建专家映射 | core 0 构建最终 token 归并链表 |
| payload_output | 多核复制专家输入/scale | 多核写回最终 token 输出 |
| endpack_* | 计数/背景预算发布准备 | 同左 |
| exchange_* | 计数/控制交换、规划、XN/CKE 发布、CCU 等待 | 同左，含复用路径 |
| barrier_* | 本核完成工作后的核间等待与缓存维护 | 同左 |

读取原则：

- 先看 **direct、idx243、Combine**，逐 rank 找 core 0 最大区间，再看其他核对应屏障。
  若 core 0 prepare 很长、其他核在其后 barrier 很长，是串行准备阻塞，不是所有核都在算。
- 若 payload 占主导，再把上述命令核数改成 8，输出改为 `diag_bf16_aiv8` 重跑。
  4→8 核不缩短 core 0 prepare 是正常的；不能因此否定多核 payload。
- `exchange_*` 不是纯链路耗时：它也包含对端等待、规划和发布。只有这里占主导，才继续用
  已有 planner timing / CCU profiler 细分。不要把核间 barrier 计成 CCU 通信时间。
  indexed 路径在 exchange 返回后、阶段时间戳之前有 `Barrier(d)`；非 core0 的 `exchange_*`
  包含这次等待。各核 exchange 近乎相等是同步边界的结果，不证明所有核同时执行通信，
  也不代表单独标作 barrier 的百分比下降后就没有空等。
- `bridge.device_interval_us` 中 `dispatch_raw_submitted` 和 `combine_raw_submitted`
  是前一 stream event 到外部 C API 之后 event 的区间，包含算子执行及提交间隙；
  对应 `host_interval_us` 仅是 host 提交时长。`layout_enqueued` 是计数读回后的
  专家排序/索引/直方图，`inverse_copy_enqueued` 是归并前逆排序复制。
  producer/raw sync 的 host 时间包含等待先前设备工作的时间，**不能再与设备区间相加**。
- device 阶段默认只报原始 SYS_CNT ticks 和本核占比，不假设 ticks=ns 或使用 AIV 主频换算。
  此时间跨度不包含 kernel 启动、入口首次缓存刷新、trace 初始化及末尾 trace 刷新，
  不能将 `total_ticks` 当作完整 host/API 时间；与适配层 event 区间并排查看。
  只有独立确认硬件 SYS_CNT 频率后才给解析器传 `--syscnt-hz`。
  不跨 rank 比绝对时间戳，不把各核/各 rank 最大区间相加冒充一个算子耗时。
- 一个诊断采样对应一次实际执行；性能报告的阶段 P50、pair P50 不保证可相加。
  summary 的 `call_p50_sum_us` 是调用 P50 之和；`comparisons` 的单位始终是百分比降幅。

回传 4 核的两个 `step_*.json`、`stages.json` 及 profile 日志；若已跑 8 核也一并提供。
若插桩异常，保留具体 rank/core/traceback，不跳过不完整记录或替换时钟单位。
硬件占比出来后再确定优化对象；不能仅凭代码循环估计这 51 ms 的构成。

## 2b. 返回映射复用与并行准备版验收（新增）

本版目标是降低完整算子耗时，最终与原生同语义基线比较。**尚无本版硬件性能数据，不能宣称已达到原生性能。**

改动：

- Dispatch 按连续 token/接收记录划分到全部 AIV 核，先计数、小型前缀和，再并行写描述符。
  首副本/fanout 按 top-k 的实际目标枚举，去掉逐 peer 扫描全部 token 的外层循环。
- 同时保存本轮的三套返回映射。Combine 直接复用，不再两次清全局索引、重新分组、构建链表；
  只恢复已校验的计数、并行发布返回头部、按缓存映射归并。缓存受本轮 Dispatch epoch 约束。
- 保持 peer-major 顺序以及每个 token 的贡献者次序。单个 peer 内不同 token 的返回排列可改变，
  但最终 token/专家归属及输出不变；不存在跨调用静态路由缓存或 CPU 选路。
- fanout payload 每核只访问自己负责的输出记录，不再每核遍历全部源记录和 fanout 链表。
- 归并 tile 从 1024 提升到 4096 元素；payload UB 为 `[0,32768)` 与 `[65536,131136)`，
  保留 planner 的 `[32768,65536)`。不改变 FP32 累加、BF16 舍入或 MXFP8 scale 格式。
- 多核相邻元数据采用 SDK `WriteGmBypassDCache`，计数 scratch 按核隔离，屏障保持可见性。
  已核对 SDK 对 A5 的实现；仍需 NPU 多轮正确性验证，CPU 测试不能代替缓存一致性验证。
- CCU direct/relay、IO die 转发、阶段数、gate 数及原来的 sequence 计算保持一致。
  支持单机和多机逻辑组，未用原生通信替换自研通信。top-k >16 自动用原元数据路径。

参考方式：原生 `TokenDispatcherWithAll2AllV` 保存 dispatch 的 permutation mapping 给 combine；
MoonEP NPU `combine.py` 接收规划阶段产生的 `dst/dup_groups/dup_loffs`。
本版参考“正向建立映射、反向复用”的结构，没有照搬 CUDA warp 或改用 SHMEM 通信。

先做第 1 步编译（新增 `INDEXED_METADATA_PASS`、`INDEXED_PAYLOAD_PASS`），再做第 2 步冒烟。
要求 `HEP_METADATA_PROFILE indexed=1 parallel_prepare=1`、vector 的 `tile_elements=4096`，
原有 oracle、跨调用复用、sequence 全部通过。多机 CPU 覆盖 EP8/16/32/64/128，不能标为多机上卡通过。

冒烟通过后，先跑第 2a 步的新版本诊断，与保留的 a605a88 诊断对照。
indexed 的 prepare 区间现在包含并行计数、内部屏障、前缀和及并行写入，不再全部是 core 0 串行工作。
同时检查 Dispatch、Combine 和完整 pair，防止仅把成本前移。

需要同版本元数据对照时，在第 2a 命令前设置 `HEP_REFERENCE_METADATA=1`，并使用新的输出目录。
此时要求 `indexed=0`，保留旧的串行准备；归并 tile 和 fanout payload 使用本版实现，
因此该对照只隔离元数据改动，不能称为完全复现旧提交。
各 rank 的元数据模式必须一致，创建握手会校验；此变量也进入回放签名。

正式性能必须关闭诊断。沿用第 2 步的设备/NIC 环境，在 4/8/16 核中测量，不凭猜测选核数：

```bash
unset HEP_PROFILE_STAGES HEP_PROFILE_PLAN HEP_REFERENCE_METADATA
for cores in 4 8 16; do
  for dtype in bf16 mxfp8; do
    torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
      --steps 243 0 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
      --dies 0,0,0,0,1,1,1,1 --width 5120 \
      --dispatch-aiv "$cores" --combine-aiv "$cores" \
      --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 10 --iterations 100 \
      --output-dir "logs/moe_native_replay/indexed_${dtype}_aiv${cores}"
  done
done
```

报告每个 case 的三组 Dispatch/Combine/pair，以及 `direct_vs_native`、`multipath_vs_native`、
`multipath_vs_direct`。不要只报告 Combine 加速比或微基准收益。
目标是两种 dtype 的完整 pair 对 native 不劣；小于 1% 的差异须用独立重复运行确认，
不能凭单轮噪声宣称达标。挑选核数的三例只能作为筛选，最终结论仍需第 3/4 步全量验证。
若仍明显落后，先回传新诊断与未插桩结果，继续定位；不隐去负结果或转用 native 冒充自研。

## 2c. indexed 专家链表写入顺序修复与数值回归

`7dfc6a5` 上报现场按启动命令和 sequence 核对为 **`0 → 243 → 2`**：
step0 六轮完成（48 条 ROUND_PASS），idx243 前四轮完成（32 条），第二次 direct
的 rank2 在 probe 失败，其余 rank 的 Gloo 断开是后续错误。
`step_0000.json status=CORRECT` 只证明 step0 正确；`summary.json PARTIAL` 并非整套通过。
日志行可合并，不用 `grep -c` 的行数当 ROUND_PASS 事件数。

源码确认了一个同步缺陷：`EmitExperts` 在同一阶段内经 `WriteGmBypassDCache`
先写 `head/next=End`，再向同一地址写真实索引，两次之间没有 DSB。
SDK 的 [GM 内存一致性说明](https://asc.gitcode.com/guide/programming_guide/advanced_programming/memory_model/memory_consistency.html)
明确指出：绕过 DCache 的同址 WAW 不保证按发出次序完成，不能以最后发出的值必然生效为前提。
这可能令返回链表缺项；CPU 的即时赋值模拟不覆盖该行为。
修复让每个 head/next 地址在阶段内**只写一次最终值**，继续在阶段末同步，
不引入逐条 DSB，不改变 CCU 协议/核数/4096 tile/误差界。
此缺陷已由源码和反序完成模型确认，**本次硬件失败是否由它导致仍需复测**。

probe 的专家输出由 token/expert ID 直接生成 BF16，Combine 也是 BF16。
MXFP8 是 Dispatch 精度，不经过这个 probe 的输出数值链；不得放宽界来容纳“FP8 量化”。
4096 tile 切分特征列，不分组专家贡献项；不会据此改变每列 FP32 累加顺序。

执行顺序：

1. 第 1 步重新编译。新增 `METADATA_STORE_ORDER_PASS single_write_per_word=1 reversed_completion=1`；
   该测试逆序完成专家映射的所有 32-bit 写入，并检查链表及元数据，覆盖 1/2/4/8/16 核、两种 Dispatch dtype 和复用。
   内含旧 `End→索引` 的失败负对照；它是 CPU 模型，不是设备访存模拟器或 NPU 通过证据。
2. **原样重跑第 2 步**，`--steps 0 243 2 --warmup 2 --iterations 3`、4核；
   两种 dtype 使用新的目录，例如 `smoke_storefix_bf16` / `smoke_storefix_mxfp8`，不用旧报告续跑。
   要求 `indexed=1 expert_list_store=single_write`、原 sequence 196/392/588 和最终 SUITE_PASS。
3. 两种 dtype 都通过后，独立重启再重复一次 MXFP8 相同顺序；
   再以 `--steps 243 0 2`、新目录验证大→小→小调用切换。顺序变化是附加覆盖，不替代原现场回归。
4. 正确性均通过才继续第 2b 步性能，保持未插桩计时。当前不跑第 3/4 步全量性能。

新版每轮打印 `MOE_REPLAY_ROUND_BEGIN`，包含 rank/step/call/round(0..5)/backend/dtype/sequence_before。
probe 失败会保存 `failure_step_XXXX_round_R_rank_N.json` 及汇总 `failure.json`：
包括错误 token/列、actual/expected/绝对误差/原误差界、失败元素数。
各 rank 在计时外汇总 probe 结果后共同报 `MOE_REPLAY_PROBE_FAILED`，不再让其余 rank
进入计时屏障并只留下 Gloo 断开。已完成调用的 CORRECT 报告保留；失败调用不写完成报告。

若仍失败，保留上述文件和完整日志，停止性能测试。可做一次诊断对照：
对**同一失败顺序和命令**设置 `HEP_REFERENCE_METADATA=1`、新输出目录（indexed=0）。
此对照仍保留新版 tile/fanout；若通过只说明问题局限于 indexed 路径或其时序，
不证明本次 WAW 是唯一原因，更不能称作完全复现 a605a88。
不要先调误差阈值、删 probe 或切换成 native 来冒充修复。

## 2d. 剩余差距：exchange 分项与 native 边界对照

ab9f454 的 16核、未插桩结果：idx243 pair 仍为 native 的约2.9～3.0倍，
idx0/2 约1.7～2.1倍；多路径对本版 direct 有约0.95%～5.04%的收益。
这些倍数用逐调用的完整 pair 计算，不将三调用求和当单调用，不把 SYS_CNT ticks 当 ns。
旧4核→新16核的加速混合了算法与核数变化，不能单独归因于 indexed。

本版先做两项变更：

- Header/Route/Mapping 原来的通用 `Read` 逐字节读 GM，改为自然对齐的32-bit字段读取。
  wire stride 及数组布局不变，不改权重、BF16舍入、返回顺序或单次写入规则。
  Dispatch `prepare_output` 本来就在 `IndexedExperts` 中并行执行；其时间仍大，
  不意味着它仍是单核阶段。本次针对其中的逐字节读取，收益须上卡测量。
- 诊断模式细分每个 exchange，并给 native AllToAllV 的前后处理加事件边界。
  使用既有 StageTiming 的备用槽位，没有新增 CCU 指令、gate、kernel 或 C ABI。
  未插桩时不安装 native hooks，也不写 exchange 分项时间戳。

先执行第1步及第2c步正确性回归；通过后沿用16核执行以下诊断。
保持原NIC/IP与干净8卡，使用CANN9.3.0，不设 `HEP_PROFILE_PLAN`，不带helper manifest：

```bash
unset HEP_PROFILE_PLAN HEP_PROFILE_STAGES HEP_REFERENCE_METADATA
for dtype in bf16 mxfp8; do
  torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
    --steps 243 0 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
    --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 16 --combine-aiv 16 \
    --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 1 --iterations 3 \
    --diagnose-stages --output-dir "logs/moe_native_replay/exchange_${dtype}_aiv16"
  python3 moe_stage_timing.py "logs/moe_native_replay/exchange_${dtype}_aiv16"/step_*.json \
    --output "logs/moe_native_replay/exchange_${dtype}_aiv16/stages.json"
done
```

要求原正确性/sequence检查通过，`HEP_METADATA_PROFILE metadata_read=fields32`。
每份 stages.json 应含 **144条native记录**（3调用×2轮×8rank×3采样），
以及 **576条HEP记录**（3调用×4轮×8rank×3采样×2方向）。不要把native记录再乘两个方向，
每条 `native_bridge` 已包含Dispatch和Combine。解析器打印两类实际计数。
每条HEP记录的core0必须有两段完整 `exchange_details`；缺失时先检查是否加载旧设备库，
不能仅凭解析器兼容旧格式而宣称本轮诊断完成。

HEP只有core0的 `exchange_details.primary/secondary` 有以下六项，各项为原始ticks：

| 分项 | 包含内容 |
| --- | --- |
| prepare_control | 恢复计数、构造本端metadata/control |
| metadata_exchange | 首gate发布、CCU计数/控制交换等待、计数缓存复制及控制校验 |
| plan | 准备offset和计数校验，以及本阶段实际使用的direct或多路径规划 |
| command_publish | metrics/候选记录、逐XN写入和缓存维护、self-copy命令、payload gate发布 |
| payload_wait | 等待CCU Done，包含对端地址/错误握手、远端就绪等待、自拷贝和数据传输，非纯带宽时间 |
| completion | 完成状态读取和记账 |

分项总和应被原core0 exchange区间包住，剩余边界/屏障开销不强行并入网络。
其他核仍可能在exchange内的屏障等待，不加总各核时间。direct的plan分项也可能非零：
direct只跳过选路求解，仍需生成offset/本rank的命令。

`native_cases[].bridge.device_interval_us` 是事件计时，`host_interval_us` 单独记录host区间：

- `dispatch_prepared`：上游计数及第一次排列；可能包含计数通信，不能全叫CPU/数据处理。
- `dispatch_post_begin`：可选量化、scale/payload AllToAllV，以及提交/等待/释放。
  **MXFP8此区间含量化，不能称作纯AllToAllV耗时。**
- `dispatch_done`：专家排列。
- `combine_prepared`：专家逆排列。
- `combine_post_begin`：BF16 AllToAllV及提交/等待/释放；依然不是纯链路服务时间。
- `combine_done`：token逆排列与加权归并。
- `combine_enter`是两方向之间的间隔，不计作某个通信阶段。

事件边界直接调用原生方法，不替换通信或改变返回张量。当前native分项只支持ALLTOALL；
若真实selector选MC2，诊断明确报不支持，不偷偷改成AllToAllV，未插桩MC2回放仍保留。
未核实SYS_CNT频率前，不把HEP ticks与native us直接相减。

诊断通过后，以相同顺序/16核重跑第2b的未插桩性能命令，对照ab9f454；
原生、direct、多路径都保留。该诊断不宣称性能目标已达成。

据结果安排下一轮：

1. publish大：优化XN发布路径前先验证可见性/握手，不盲删Flush或gate。
2. metadata/等待大：核实同组单机可收缩阶段。当前EP8单逻辑组的Dispatch首段、Combine末段
   payload都只到self，但仍执行两阶段协议；可以设计单阶段特化，同时保留EP32多组/跨机协议。
   4d90b45 尚未实现阶段收缩；第2e步新增可选实现，需独立完成正确性及性能验收。
3. payload_wait大：再用CCU/HCCL profiler分清远端就绪与实际传输，按相同rank/调用看关键路径。
4. Dispatch映射/数据处理仍大：根据本版fields32的实测决定继续向量化描述符或调整tile。

回传两种dtype的 stages.json、原始step_*.json和16核未插桩逐调用三基线数据。
失败保留日志并停止；不要因为所有核 exchange 相同就宣布“网络已成唯一瓶颈”。

## 2e. 单机单组一阶段：先回归，再与两阶段/原生对照

本版新增 **`HEP_SINGLE_GROUP=1`**，默认0仍为两阶段。不是删除计时区间：

- Dispatch 从原始输入按目标rank去重、直接打包，执行一次计数+payload交换，再展开专家记录。
  省掉原先只到self的首副本阶段及其fanout中间复制。
- Combine复用本次Dispatch的反向映射，先在专家rank加权归并，执行一次返回交换，
  然后在源rank按原顺序归并输出；省掉原先只到self的末段。保留FP32累加/BF16舍入语义。
- 一方向仍为1个AIV+1个CCU launch；pair的payload阶段4→2，默认计数复用时gate/sequence增量7→4。
  Dispatch仍交换计数，Combine仍交换新错误/背景预算控制；没有删除必要的握手、Flush或错误传播。
- 仅当所有rank属于**同一物理节点、同一逻辑组，且indexed映射可用**时启用。
  多节点EP16/32/64/128、多逻辑组、reference metadata均回退两阶段。
  启用判断不依赖EP=8；跨机去重与机内direct/relay仍保留。
- 继续使用既有CCU规划/传输与IO-die转发，不改为AIV搬运远端payload。
  matrix微基准协议不变。本次不宣称性能已达到native，必须实测完整边界。

参考原生 `TokenDispatcherWithAll2AllV` 的结构：Dispatch保留permutation反向映射，
Combine在通信前后复用映射完成unpermute/加权归并，而不是重建分组并绕行self通信。
本次沿用这种简化数据流的思路，不直接替换成原生通信调用。
我们的按目的rank去重、专家展开和BF16部分和仍需独立验证；不能把AllToAllV裸调用当成同语义baseline。
服务器MoonEP A5适配中的批量GM↔UB搬运也支持继续优化payload，而非恢复标量逐字节循环；
本次只收缩冗余阶段，不宣称已完成MoonEP式跨tile通信流水。

EP32仍按 [FUSED_VALIDATION.md 第8步](FUSED_VALIDATION.md#8-四节点-ep32-验收) 验收四节点8卡，
使用真实global rank的nodes/groups/dies和拓扑，不复制单机die配置冒充跨机。
即使设置HEP_SINGLE_GROUP=1也应报告single_group=0、每方向stages=2，
可在该测试命令追加 `--expect-single-group 0` 断言。没有跨机卡时该硬件项保持待测。

### 2e-1 编译与合成协议回归

先按第1步重新编译；需新增 `SINGLE_GROUP_CPU_PASS`、`INDEXED_PAYLOAD_PASS`、`ABI_CHECK PASS`。
设备参数ABI已更新，必须使用同次编译的两个so，不能混入旧libhep_device.so。
CPU覆盖独立两阶段oracle、BF16/FP8、正负权重、ragged/零token、核数1/2/4/8/16，
以及EP16/32/64/128回退资格；这不是多机硬件验证。

保持原NIC/IP、CANN9.3.0，使用空闲卡，工作目录仍为本examples目录：

```bash
unset HEP_REFERENCE_METADATA HEP_PROFILE_PLAN HEP_PROFILE_STAGES HEP_DEBUG_WAIT_POLLS HEP_DEBUG_CCU_BUILD
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
LIB="$PWD/build_vector/libhierarchical_ep.so"
for dtype in bf16 mxfp8; do
  ASCEND_RT_VISIBLE_DEVICES=0,1 HEP_SINGLE_GROUP=1 \
    torchrun --standalone --nproc_per_node=2 test_distributed.py \
    --group-size 2 --dies 0,0 --tokens 8 --width 5120 --iterations 6 \
    --dispatch-dtype "$dtype" --combine-dtype bf16 --signed-inputs \
    --dispatch-aiv 4 --combine-aiv 4 --expect-single-group 1 --library "$LIB"
done
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
for dtype in bf16 mxfp8; do
  HEP_SINGLE_GROUP=1 torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 8 --dies 0,0,0,0,1,1,1,1 --tokens 8 --width 5120 --iterations 100 \
    --dispatch-dtype "$dtype" --combine-dtype bf16 --signed-inputs --enable-l1 \
    --dispatch-aiv 16 --combine-aiv 16 --expect-single-group 1 --library "$LIB"
done
# 关闭计数复用，仍为单阶段；以及多逻辑组自动回退。
for scenario in no_reuse fallback; do
  extra=(--group-size 8 --expect-single-group 1 --no-reuse-counts)
  if [[ "$scenario" == fallback ]]; then extra=(--group-size 4 --expect-single-group 0); fi
  HEP_SINGLE_GROUP=1 torchrun --standalone --nproc_per_node=8 test_distributed.py \
    "${extra[@]}" --dies 0,0,0,0,1,1,1,1 --tokens 8 --width 5120 --iterations 6 \
    --dispatch-dtype mxfp8 --combine-dtype bf16 --signed-inputs --enable-l1 \
    --dispatch-aiv 16 --combine-aiv 16 --library "$LIB"
done
for injection in invalid_rank capacity combine_background; do
  HEP_SINGLE_GROUP=1 torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 8 --expect-single-group 1 --dies 0,0,0,0,1,1,1,1 \
    --tokens 8 --width 5120 --dispatch-dtype mxfp8 --combine-dtype bf16 \
    --dispatch-aiv 16 --combine-aiv 16 --inject "$injection" --library "$LIB"
done
```

启用时 `HEP_SCHEDULE_PROFILE single_group=1 dispatch_stages=1 combine_stages=1`，
`HEP_SCHEDULE_OPTIONS pair_epochs=4`，默认Combine metrics为cached_phases=1、control_rounds=1、count_rounds=0、payload_rounds=1。
no_reuse改为cached_phases=0、control_rounds=0、count_rounds=1，pair_epochs仍4。
100轮结束sequence=400；fallback的6轮结束sequence=42，标记single_group=0、stages=2。
错误注入应分别打印 `HEP_EXPECTED_ERROR_PASS`，不能挂死或只一个rank报错。
全部断言由脚本执行，不要求均衡合成路由一定分流。
多组EP8回退只验证通用协议，**不冒充EP32真实跨机通过**。

### 2e-1a 负预算错误码保留回归（e52d95f现场问题）

e52d95f的一阶段双卡、EP8双dtype 100轮、no-reuse和多组回退已由实验机报告通过；
负Combine背景预算注入完成了sequence=4并在所有rank报错，但错误码被覆盖成3。
根因是最终indexed返回记录数校验在已有错误时仍执行：取消payload后，接收数不满足正常约束，
原有BadRoute=1被BadRecord=3覆盖。两阶段最终校验也有同类风险，其次阶段准备也需保留既有错误。
本修复仅在无错误时校验返回完整性；仍执行规定的通信握手，正常返回缺记录仍报BadRecord。
**阶段枚举未变：2=CombinePrimary，3=CombineReturn；一阶段没有重新编号。** 不改注入期望值。

先执行第1步重编译，新增 `REVERSE_ERROR_PASS`；CPU覆盖EP2/8/32、每个rank作为故障源、
计数复用开/关、一/两阶段及正常短返回检查。已有100轮无需先全部重跑，优先执行下面的四项：

```bash
unset HEP_REFERENCE_METADATA HEP_PROFILE_STAGES HEP_PROFILE_PLAN HEP_DEBUG_WAIT_POLLS
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
LIB="$PWD/build_vector/libhierarchical_ep.so"
for mode in 0 1; do
  for reuse in on off; do
    extra=()
    if [[ "$reuse" == off ]]; then extra=(--no-reuse-counts); fi
    HEP_SINGLE_GROUP="$mode" torchrun --standalone --nproc_per_node=8 test_distributed.py \
      --group-size 8 --expect-single-group "$mode" --dies 0,0,0,0,1,1,1,1 \
      --tokens 8 --width 5120 --dispatch-dtype mxfp8 --combine-dtype bf16 \
      --dispatch-aiv 16 --combine-aiv 16 --inject combine_background \
      --library "$LIB" "${extra[@]}"
  done
done
```

四项都应rc=0、`HEP_EXPECTED_ERROR_PASS combine_background`，脚本仍要求所有rank错误码=1。
通过后继续第2e-2真实路由正确性，再执行第2e-3性能；不能将本项预期错误当作数值通过。
若仍为3或超时，保留完整status和日志，不把expected改成3。

### 2e-2 真实路由完整算子正确性

先测已能运行的MXFP8，再测BF16；原生rc=15时保留现场，确认干净卡后重试，
不能用skip-native或放宽数值界代替通过。三个backend、完整Dispatch+Combine均保留。

```bash
for dtype in mxfp8 bf16; do
  HEP_SINGLE_GROUP=1 torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
    --steps 0 243 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
    --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 16 --combine-aiv 16 \
    --expect-single-group 1 --library "$LIB" --warmup 2 --iterations 3 \
    --output-dir "logs/moe_native_replay/single_smoke_${dtype}"
done
```

需要 `MOE_REPLAY_SUITE_PASS`、summary COMPLETE、全部probe通过，不能用冒烟P50宣称性能。
初始化/step JSON新增schedule；每调用HEP sequence增量为 `4×(2+2+3)×4=112`，
顺序结束为112/224/336。脚本从runtime读取schedule核对，已取消写死7。
每个调用仍独立构建反向映射，不能复用前一调用路由/计数。

### 2e-3 同一提交、未插桩的性能对照

正确性通过后，先按以下两模式各跑一遍；卡窗口允许时反向再跑1/0（新目录），
避免将环境变化当收益。保留各自native基线，不把旧提交或微基准作为完整算子分母。

```bash
for dtype in mxfp8 bf16; do
  for mode in 0 1; do
    HEP_SINGLE_GROUP="$mode" torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
      --steps 243 0 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
      --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 16 --combine-aiv 16 \
      --expect-single-group "$mode" --library "$LIB" --warmup 10 --iterations 100 \
      --output-dir "logs/moe_native_replay/single_perf_${dtype}_mode${mode}"
  done
done
```

回传每个idx的native/direct/multipath Dispatch、Combine、pair P50，以及schedule、
规划器profile、实际分流量；分别计算“一阶段vs两阶段同策略”“multi vs direct”“multi vs native”。
`comparisons`单位是percent_reduction；call_p50_sum是多调用求和，不是一次调用延迟。
一阶段若仍落后native，如实报告。多路径收益不能替代达到native性能的验收。

### 2e-4 必要时重测分项（不参与性能结论）

第2e-3仍有明显差距时，复用第2d命令，前缀加 `HEP_SINGLE_GROUP=1`、参数加
`--expect-single-group 1`，使用新的 `single_exchange_*` 输出目录。
解析器要求单阶段Dispatch只有secondary exchange、Combine只有primary exchange；
已省去的阶段时间为0，不能要求旧版本每方向两段exchange。
关注实际执行阶段的metadata/publish/payload_wait以及专家展开/最终归并，
按同rank同调用看关键路径，不跨rank相加，不假设ticks=ns。
完成这轮局部对照后再决定第3步全量259调用，避免一开始占用大量卡时。

## 3. 同进程跑全部 259 次，支持续跑

第 2 步通过后执行；每个 dtype 仅一次 torchrun。

```bash
for dtype in mxfp8 bf16; do
  torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
    --all-steps --dtype "$dtype" --native-quant-type W4A8MXFP \
    --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 4 --combine-aiv 4 \
    --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 10 --iterations 100 \
    --output-dir "logs/moe_native_replay/full_${dtype}" --resume
done
```

`--resume` 校验归档、源码、二进制、环境、配置签名，只跳过已完成且正确性通过的调用；
可先用相同 10/100 参数跑 `--steps 0 243 2`，再 `--all-steps --resume` 补齐。
注册容量始终按整份归档的上界分配，避免子集和全量改变布局/索引上限。
当前使用所有调用的总专家记录数上界作为通用 arena 容量，实际传输/输出仍只处理有效记录。
这会保留较大的 HBM 缓冲区，但不在每次调用重新分配/清零整个 arena；两策略使用同一份缓冲区。
原生算子内部固有的动态分配保留，HEP 专家排序结果等可变输出仍由框架分配，均在计时范围内。

中断后先确认旧 rank 进程退出，不并发启动两份测试；失败调用不生成有效完成报告。
更换库、代码、核数或精度后换输出目录，不合并旧结果。初始化报告对应本次进程会话；续跑重新初始化一次正常。

## 4. 报告同语义收益与时间拆解

`summary.json` 中分别报告 Dispatch、Combine、pair、host_pair：

1. `direct_vs_native`：我们的完整 direct 实现相对原生。
2. `multipath_vs_native`：我们的完整多路径实现相对原生，**本次主要指标**。
3. `multipath_vs_direct`：同一实现增加多路径的增量收益。

每调用按最慢 rank 的事件/墙钟样本统计六轮 P50；同后端两轮取平均。
总体先累加每调用时间，再求降幅，不能直接平均百分比。COMPLETE 必须覆盖 259 次、3,094,123 个 token。
同时保留 `step_NNNN.json` 原始样本、native 实际分支、精度、代码/库 hash、plan 与 sequence。
不要与之前 `full_dispatch_combine_prequantized_input_v1` 或 raw-matrix 报告相除，边界不同。
事件时间含 host 提交间隙，host_pair 还含最终同步；这是当前算子接口链的实际成本，不是纯链路带宽。

启动耗时看 `initialization.json`；每调用看 `wall_breakdown_by_rank`：
`prepare_seconds`、`rebind_seconds`、`oracle_seconds`、`measured_loop_seconds`、`case_wall_seconds`。
`rebind_seconds` 单列切换策略/真实 token 数时的安全同步与检查；固定调用的重复测量不包含此边界设置。
因此这是稳态算子链对比，模型接入时仍需计入形状更新/调度成本，不能冒充模型端到端收益。
原生算子的首次懒初始化可能记入第一次 oracle。
默认每调用六轮共 **6×(2+10+100)=672 次 pair**；其中 HEP 448 次，native 224 次。
不能用单个 pair P50 除以整套测试墙钟声称“99.9% 都是初始化”。
持久化消除了逐调用重启/注册，但数百次真实执行和正确性检查仍需时间，不预报全量必定少于一小时。

## 开发机验证边界

服务器 cam_lyw_92 中做 CANN 编译、CPU 非均匀/空 token/策略切换数值 oracle、源码 selector 阈值和量化模式检查、
报告/续跑校验；开发机无 NPU。以上是待实验机执行的完整验证流程，不宣称原生或新复用接口已经上卡通过。
MC2 路径只在选择条件成立时调用；这份 EP8 真实数据不会覆盖 MC2 硬件执行，不能用 ALLTOALL 的通过标记替代它。

2026-12-03 单机阶段收缩实现：已在服务器 `cam_lyw_92`（CANN9.2编译环境、无NPU）完成
`SINGLE_GROUP_CPU_PASS`、`INDEXED_PAYLOAD_PASS`、全套CPU测试、CCU图ABI检查和vector设备/host库编译。
CPU单阶段输出与独立两阶段参考逐字节比较通过；不代表设备并发/缓存可见性、CCU注册或实际跨机验证。
实验机仍按本文使用 `yuanwen_dsk` CANN9.3.0。
