# 真实矩阵通信入口：CCU 自拷贝重叠与动态比例验证

环境：`yuanwen_dsk` / CANN 9.3.0；不要求降级到 9.2。此分支测 **计数交换＋AIV planner＋CCU raw payload**，不是完整 Dispatch/Combine，不包含专家映射、pack、量化或归并。

## 1. 拉取与编译

保留现场改动，先检查工作区；不执行 reset/clean。干净时：

```bash
cd /home/l00934901/sgl-kernel-npu-hier-ep
git status --short
git fetch origin +refs/heads/feature/matrix-comm-test-wip:refs/remotes/origin/feature/matrix-comm-test-wip
git switch feature/matrix-comm-test-wip
git merge --ff-only origin/feature/matrix-comm-test-wip
git rev-parse HEAD
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
cd examples/a5_hierarchical_ep
mkdir -p logs
set -o pipefail
bash build.sh 2>&1 | tee logs/build_matrix.log
```

要求 `SELF_COPY_PLAN_PASS`、`WATERFILL_PASS`、`FAST_PLAN_PASS`、`COMPACT_DISPATCH_COMBINE_PASS`、原有 CPU、GLOBAL_PLAN、ABI、BUILD PASS，以及 `MATRIX_CPU_PASS`、5 项 Python matrix tools 测试通过。必须原地重编译 host/device 两个库；内部 Layout 新增只读拓扑区，旧二进制不能混用。三个 CCU profile 分别独立注册，标记 `kernels=3`，其中 matrix profile 复用生产 builder，仅 `stages=1`；正式 Dispatch/Combine 仍各自一次 AIV＋一次 CCU 执行。

## 2. 双卡短回归：零流量、非对称、自发自收、空发送 rank

先确认卡空闲，物理卡 0/1 及 die 映射须按现场核对：

```bash
timeout --kill-after=10s 180s torchrun --standalone --nproc_per_node=2 matrix_bench.py \
  --steps fixtures/matrix_2rank.json --all-steps --dies 0,0 \
  --dtype bf16 --width 256 --warmup 2 --iterations 3 \
  --output logs/matrix_2rank_smoke.json
```

同一个 handle 完成所有矩阵及四个 ABBA 轮次，每轮更换 payload 标签，计数/输出准备在计时外。默认四轮ABBA；`--planner-ablation` 改为第4b步的六轮。每次调用 sequence 严格 +2；每轮都强制预检一次，因此默认总调用数为 `矩阵数 × 4 × (1 + warmup + iterations)`。上述命令最终 sequence=192。要求所有 `HEP_MATRIX_RUN_PASS` 及最终 `HEP_MATRIX_BENCH_DONE`。

每次只上传本 rank 的行计数；CCU 在计时区间内汇齐完整矩阵，不能改成 Host 上传全矩阵来规避协议。source-rank 顺序的接收区按完整字节校验，包含记录源/目的/序号、标签和非零尾部，不仅校验目的 rank。

若超时，先用独立进程加 `HEP_DEBUG_WAIT_POLLS=100000` 重跑最短用例，保留两个 rank 的 `HEP_WAIT_TRACE`；随后可用 1000000 复核。matrix 的 AIV phase=DispatchExpand(1)，CCU 内部 phase=0，属预期。每次先等 counts gate，再等 payload gate；期望 epoch 连续 1/2、3/4……。失败后终止该测试进程，不 close/reuse 超时 handle，不继续 EP8/性能。

### 2r. `rc=4` 注册回归：SUB 与双变量条件跳转

`bcccf7d` 的 CANN 9.3 双卡日志显示：`CcuKernelTryRegister -> GetInstrCount: Unsupported repType[11]`，失败在第一个 FullCounts profile。这里的 repType 是 CCU 中间表示类型；对应 HCOMM 的 `SUB`，并非“重复次数”。新增 `chunks -= 1` 经 SDK `Variable::operator-=` 调用 `CcuVariableSubImmToVar`。旧构建动态符号表也确实引用了此函数。注册时会构建整个循环体，`capacity=7`、执行时 chunks=0 也不能避免触发。

`c43fa3f` 去掉 SUB 后，构图成功，但 `RegisterEnd` 报 `Cannot translate Jump To Label ... __ccu_wh_0_end ... supportCcuV1 is false`。HCOMM 的 `CcuRepJumpBase::ValidateInsGeneratorForJump` 明确区分比较形式：变量对变量的 EQ/NE 构造器把 `supportCcuV1` 设为 false，变量对立即数的 EQ/NE 则为 true。故此次对应 `completedChunks != chunks` 的双变量比较；`supportCcuV1=false` 是这条中间表示的属性，不是设备模式开关。日志不能证明 A5 不支持所有循环。源码依据：HCOMM `603f6e1` 的 `ccu_rep_jump.cc` 和 `CcuKernel::WhileBeginVar`；现场 SDK 仍须上卡确认。

当前修复在 **Host 注册时**用 `floor(allocated_send_bytes / SelfChunkBytes)` 展开块数上界（发送区长度含分配对齐）。运行时只用 `chunks == i` 和 `active != 0` 两种立即数条件：到达实际块数后关闭后续块；不使用 SUB、双变量比较、GT/GE 或 runtime while。小于约 2GiB 的发送区上界为 0，完全不生成大块分支。实际 chunks 仍来自 AIV，Host 不参与每轮 planning。原有 bulk/tail `LoopGroup`、大数据分块、CCU 自拷贝及远端通信重叠保留。matrix 的后续 recordBytes 已校验不超过分配 stride，故预注册上界也覆盖可变记录宽度。

共享 command XN 仍为双卡 24、EP8 54；之前增加了 5 个，self 源/目的地址复用已有槽位。内部 active 变量不属于共享 command XN。没有证据支持“49 个变量触及硬件上限”。

第 1 步须有 `CCU_GRAPH_ABI_PASS no_sub_imports=1 no_while_imports=1 no_var_compare_imports=1`，这是最终 host 库的符号审计，**不是硬件注册成功**。先执行以下最小注册复测：

```bash
set -o pipefail
HEP_DEBUG_CCU_BUILD=1 timeout --kill-after=10s 180s \
  torchrun --standalone --nproc_per_node=2 matrix_bench.py \
  --steps fixtures/matrix_2rank.json --all-steps --dies 0,0 \
  --dtype bf16 --width 256 --register-only \
  2>&1 | tee logs/ccu_register_regression.log
```

要求 `HEP_REGISTER_BEGIN` 有 `self_chunk_bound=0 self_chunk_control=unrolled_immediate`（本双卡小 fixture），两个 rank 各有三个 `HEP_REGISTER_PROFILE_PASS`、`HEP_REGISTER_PASS command_variables=24` 及 `HEP_REGISTER_ONLY_PASS payload_executed=false`。只注册模式会正常 close，不上传测试 payload，也不输出性能 JSON。通过后依次执行 **第 2、2a、3 步**；正确性全部通过后执行 **第 4b 步**测 planner 开销。性能测试不设置 `HEP_DEBUG_CCU_BUILD`。

失败即停，保留完整日志及 HCCL 底层日志，不调整变量数或删除对角线。新增 `HEP_SHARED_ALLOC_PASS`、`HEP_REGISTER_BEGIN/FAIL` 给出 rank/die/profile；`HEP_CCU_BUILD_EXCEPTION/EMIT_FAIL` 保留构图异常/API；`HEP_CCU_BUILD_STAGE` 给出 MS、event、loop body、chunk/bulk/tail group 等构造位置。若 `HEP_CCU_BUILD_RESULT ... stage=body_complete rc=0` 后仍注册失败，说明 callback 已成功，需查 SDK 后续指令计数/翻译/分配日志，不能把最后一个构图标记当成失败指令。

修复依据是上述 SDK 包装器、HCOMM 枚举及现场错误相互吻合；开发机仅能在 `cam_lyw_92` 编译和做 CPU/ABI 检查，CANN 9.3 上的注册、数值正确性仍需本节上卡验证。

与旧 EP8 的核对基准是 `430ff0b` 的 `examples/a5_ccu_urma_route_probe/op_kernel_ccu/grouped_local_copy_kernel.cc`、`common/group_copy_plan.h` 和 `eid_alltoallv_kernel.cc`：

| 项目 | 旧 EP8 | 当前实现 |
| --- | --- | --- |
| 自拷贝资源/几何 | 64 个 MS、8 个 event，8×32KiB | 相同 |
| 单个 loop body | HBM→MS、wait、MS→HBM、wait | 相同 |
| bulk/tail | 两个固定 loop 模板；立即数条件控制 LoopGroup | 相同参数及分支形式 |
| 与远端重叠 | 发全部 WriteNb → GroupedLocalCopy → 等远端 | 同一顺序，使用 public `ccu::Write`/EventWait |
| 大小限制 | Host 拒绝单次 selfBytes > 2GiB | 超大 selfBytes 按容量上界在注册时展开，无运行时 while |
| 参数来源 | Host FillInlineArgs | AIV 写 XN，保持 device planning |

在服务器 Docker 中直接取旧提交的 `group_copy_plan.h` 与当前 `SelfCopyPlan` 做 28,242 个输入对照通过：小于 SelfChunkBytes 时四个 go 字段完全一致；跨 chunk、2GiB 边界及多 chunk 时，逐块按旧版解码的字节覆盖完全一致。此为 CPU 参数证据。新算子还有跨阶段资源复用和全 rank 错误保护，不能据此宣称完整 CCU 图已经等价上卡通过。

### 2a. 本版必测：CCU 自拷贝分组边界与重叠

第 2 步通过后，保持其他参数，把输入换成 `fixtures/matrix_self_copy.json`：

```bash
timeout --kill-after=10s 300s torchrun --standalone --nproc_per_node=2 matrix_bench.py \
  --steps fixtures/matrix_self_copy.json --all-steps --dies 0,0 \
  --dtype bf16 --width 256 --warmup 2 --iterations 3 \
  --output logs/matrix_self_copy_smoke.json
```

六步覆盖 32KiB 切片前后、256KiB 分组前后、多组、纯自拷贝、混合远端流量、最后全零。要求全字节 oracle 通过，最终 sequence=288；注册新增 `self_copy=ccu_grouped self_overlap=1`。这两个标记表示构建方式，不能单独证明硬件执行重叠。

可使用现场已验证的卡可见性配置选择物理卡 0/4、`--dies 0,1` 再跑一次；不能只改 die 参数。2GiB 以上的分块参数有 CPU 覆盖，但此短测试不覆盖实际超大自拷贝。

若 timeout，按第 2 步抓 trace；新增 CCU step=19 表示进入本地分组拷贝，step=20 表示已返回，step=14 仍是等待远端写完成。保留具体 API/rank/die。不要通过删除对角线让正确性测试通过。

## 3. EP8 真实矩阵冒烟与复用

**以下是旧mooncake基准示例，不是脚本对数据集的限制。** 示例输入为 `steps_mooncake_k256.json`：87个矩阵、每个64项。`--step`表示输入数组索引，不保证等于模型step；其他数据集按3a处理。现场已报告 SHA256 `671ef2744ef4c3e9c5f4e8e7526b66c56e31779b69286f9521c47a809644bbe1`，总记录 13,743,918；脚本保存实际 SHA，差异须说明，不能聚合/归一化/重建专家路由。

```bash
export MATRIX_STEPS=/home/l00934901/profiling/ep8-moe-gain-envelope/s5/steps_mooncake_k256.json
export DIE_MAP=0,0,0,0,1,1,1,1
sha256sum "$MATRIX_STEPS"
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 matrix_bench.py \
  --steps "$MATRIX_STEPS" --step 0 --step 40 --dies "$DIE_MAP" \
  --dtype bf16 --width 256 --enable-l1 --warmup 2 --iterations 3 \
  --output logs/matrix_ep8_smoke.json
```

`--width 256 --dtype bf16` 等于旧冒烟的 512 bytes/record；新默认 width=5120，请勿把两种宽度的时间直接比较。此处先验证控制与字节正确性，两矩阵四轮最终 sequence=96。L1 候选必须在现场 graph 中存在；可追加已验证 `--manifest` 测 helper，禁止凭空构造 EID。

通过后原命令改 `--iterations 100` 测复用，并分别使用 BF16、MXFP8 默认 width=5120 验证。矩阵模式不使用 MoE count cache，每次都有一轮新计数交换。指标应为 `count_rounds=metadata_rounds=payload_rounds=1`，direct 的 plan_calls=0，多路径=1；同机模型前后峰值与方案一致性自动检查。零 alternate 是合法结果，不要求 hot 必须分流或有收益。

### 3a. 第二数据集：f3long_mooncake_256

**已有恢复好的token路由矩阵随仓库提供，直接使用第3b节，无需重做raw导出。** 本节raw流程仅供拿到另一份采集后重新导出时使用。

新增数据独立保存为 `steps_f3long_k256.json`，不覆盖旧 `steps_mooncake_k256.json`，不删除旧结果。新文件使用自己的SHA、矩阵数和输出目录；旧SHA和CPU表仍准确描述旧输入，并未失效。不同数据集不直接相减绝对耗时，分别在同一输入上做A/B/C和32/64后端对比。**<10µs仍是性能目标，逐数据集、矩阵报告，不因为输入变了而取消。**

采集机转换流程：

1. 优先检查反馈中标为 `f3c_k256` 的 `f3/raw2`，用采集命令/日志核实确实对应 `f3long_mooncake_256`。`f3/raw`被报告为k8，先作为另一采集保留；不把两次采集拼接，不仅凭目录名认定数据源。开发服务器当前没有找到这两份原始目录，以下审计须在持有原始文件的机器做。
2. 阅读dump写入处、raw文件头和少量原始记录，确认是“每调用完整8×8矩阵”还是“每rank一行8项”，以及是否为同一通信阶段、是否是增量record数。如果分rank输出，按同一采集/调用/层/阶段标识对齐8行，再形成矩阵；不盲目将不同rank的第n行拼接。若已输出完整矩阵，确认是否每rank重复输出同一个全局矩阵，避免重复计入。单位必须是record数；bytes、累计计数或不同阶段不能直接当作本测试计数。
3. **不要求按40层折算step，不要求87个样本。** 每次通信调用的完整矩阵即可逐个输入；不把40层求和、平均或抽一层冒充原始调用。实际有52、51、2080或其他数量都可以，只要能追溯到完整记录。`dump0=40`不能单凭名称判断需要跳过40行，要从采集脚本确认它是起点、已有文件行数还是其他字段。
4. 有明确采集区间/预热标记时按其过滤，并逐条记录剔除理由；无法确定时先保留所有完整调用，标为 `warmup_filter=unverified` 的原始采集回放，可以验证通信和planner，但不宣称是“纯有效prefill业务分布”。缺rank或残缺记录应报错并定位，不补零、不造token。不依据测得收益筛选数据。
5. 转换输出为JSON二维列表：外层每个元素是一份按src-major排列的64个非负整数。同时保留 `steps_f3long_k256.provenance.json`：数据集名称及证据、原始文件路径/SHA、采集session、转换脚本版本/命令、计数单位/阶段、每个输出索引对应原始文件/行/调用/层标识（未知可null）、保留/排除数及理由。别把元数据塞进矩阵文件；本脚本只读取纯矩阵列表。
6. 执行审计，不需要NPU：

```bash
python3 audit_matrix.py --steps /实际路径/steps_f3long_k256.json \
  --output logs/f3long_k256_input_audit.json
```

审计报告实际矩阵数、SHA、总量、各矩阵行列和及候选索引。`selected_indices`依据最小/最大非零跨rank量、最大源倾斜选取并去重，仅用于短回归/初步性能，不代表完整分布；self-only和全零矩阵仍保留。旧数据的step0/40含义和峰值常数不能套用到新数据。
7. 第3步短回归将 `MATRIX_STEPS` 改为新文件，用上述候选索引替换 `--step 0 --step 40`；然后按第4d步分别跑MXFP8/BF16的新旧后端对照，另起 `logs/f3long_k256/` 输出。正确性可使用 `--all-steps` 覆盖实际全部矩阵，按资源情况用多个 `--step` 分段跑性能并保存索引覆盖表。不要为了套旧文档而补足/截断成87个矩阵；最终分布报告须说明覆盖和缺失，不能只挑正收益样本。

无需为切换数据修改算子或现有JSON loader。`benchmark_planner_cpu.cc`的内置两份矩阵继续用作旧输入回归，不把其中CPU数值/峰值期望写进f3long报告。新数据应核对32/64计划一致性和资源模型，而非旧矩阵的具体峰值。

### 3b. 已恢复的 f3long token 路由矩阵（直接拉取使用）

用户已确认这组token路由来自 **f3long_mooncake_256**。从开发服务器保留的 `ep8-prefill.jsonl` 备份恢复（文件在服务器上名为 `routes.jsonl`），原始SHA256为 `1c1c0ed89df01667fb602921cbbf987617cc12d942ca29ffe56f6af78404b796`。**不需要实验机原始dump，不需要再写适配器。**

目录：`fixtures/f3long_mooncake_256/`。已提交纯矩阵JSON、`provenance.json`、`audit_ep8.json`、`simulator_verification.json`，未复制73MB token原文件进代码仓。

| 文件 | 用途 | 矩阵数 |
| --- | --- | ---: |
| `steps_ep8.json` | 现有8卡实验直接回放 | 259 |
| `steps_ep32.json` | 32 rank的round-robin映射输入，供后续多机验证 | 259 |
| `steps_ep64.json` | 64 rank的round-robin映射输入，供后续多机验证 | 259 |

EP8矩阵文件SHA256：`6adacdbd10fa7833b78dea615cd017b882bfaeda48e3102d843187dd6a01bc99`。其他文件SHA在provenance中。每份总计 **3,094,123 token、18,564,738专家记录**。文件索引与原始call/layer/source行号的一一对应见provenance；当前call为42–300，沿用输入已保留的调用，不再额外过滤或按40层合并。

恢复规则与模拟器一致：

- 每 `(step, layer, source_rank)` 的第 `t` 个token，目标EP为E时源卡=`source_rank*(E/8)+t%(E/8)`。本次scale=1，不复制token、不抽样其他调用；**不是历史EP32 mixed4x负载的恢复**。
- 64-rank专家placement使用已知连续分配 `placement64[e]=e//6`。目标EP的专家卡=`placement64[e]//(64/E)`，因此EP8是 `e//48`、EP32是 `e//12`。EP8是同一placement按8卡折叠的模拟器部署口径，不另行证明采集部署的EPLB状态。
- 每个token的6个专家命中分别加1，**同一目的rank上的两个专家计两条记录**；保留self，不做节点/rank去重，不从manifest的ntok补假token。每个EP8源行和=真实token数×6。
- 这是模拟器 `native_prefill_anchor.expert_splits` 的逐专家记录矩阵，可直接输入通信微基准。不是生产分层dispatch去重后的阶段矩阵，也不是节点归并后的combine矩阵；不能拿同一个矩阵改dtype就称为真实Combine流量。

在服务器Docker中直接调用原模拟器 `load_routes`、`mapped_routes`、`placement`、`expert_splits` 核对全部259组的EP8/32/64输出，要求逐元素相等；结果为 `SIMULATOR_MATRIX_MATCH_PASS`，来源代码SHA见验证JSON。另外检查每个源行守恒、总量守恒、EP32/64按源/目的分组折叠与EP8完全一致。以上是CPU语义校验，不是NPU运行证据。

**给DeepSeek的执行顺序：**

1. 拉取本提交，按第1步编译，使用现有CANN9.3。将输入变量改为仓库内文件：

```bash
export MATRIX_STEPS="$PWD/fixtures/f3long_mooncake_256/steps_ep8.json"
export DIE_MAP=0,0,0,0,1,1,1,1
sha256sum "$MATRIX_STEPS"
python3 audit_matrix.py --steps "$MATRIX_STEPS" --output logs/f3long_k256/input_audit.json
```

2. 第3步的EP8冒烟命令用此输入，将 `--step 0 --step 40` 替换为 **`--step 0 --step 2 --step 243`**，追加 `--planner-ablation`，输出改为 `logs/f3long_k256/smoke.json`。warmup=2、iterations=3时，三矩阵、六策略轮最终sequence=216。索引来自纯流量审计：0最大源倾斜，2最小非零跨rank量，243最大跨rank量；与旧mooncake索引含义无关。
3. 通过后按第4d节做register32/compact64两后端、MXFP8/BF16的A/B/C性能，同样使用上述三个索引和 `logs/f3long_k256/` 独立输出；**不要对新输入断言旧step0/40的具体峰值常数**。检查同一输入的32/64计划一致性和B零发布分流。仍超10µs时用第4d的profile诊断。
4. 之后以 `--all-steps`、短iterations检查259组正确性；性能可分段重复多个 `--step`，记录覆盖范围。8卡只运行EP8文件，不把64×64矩阵截成8×8使用。

如需从另一份同schema token文件重建，可运行：

```bash
python3 restore_route_matrices.py --routes /实际路径/ep8-prefill.jsonl \
  --out-dir /新输出目录 --dataset f3long_mooncake_256 \
  --dataset-evidence 已核实的采集记录 --ep 8 32 64
```

可选 `--placement64 placement.json`、`--manifest manifest.json`；manifest只使用 `dropped_dummy_calls`，token数量总是读取topk_ids。缺rank、重复rank、非法专家会报错，空列表合法。自定义placement必须384专家、每个EP64 rank恰好6个专家。源码和输入SHA自动记录；不要覆盖本次已验证文件。

## 4. 正式性能

关闭 `HEP_DEBUG_WAIT_POLLS`，卡空闲时执行：

```bash
unset HEP_DEBUG_WAIT_POLLS
timeout --kill-after=15s 1800s torchrun --standalone --nproc_per_node=8 matrix_bench.py \
  --steps "$MATRIX_STEPS" --step 0 --step 40 --dies "$DIE_MAP" \
  --dtype mxfp8 --width 5120 --enable-l1 --warmup 10 --iterations 100 \
  --output logs/matrix_mxfp8_selected.json
```

BF16 重复一次，使用不同输出文件。先完成代表步骤，再用 `--all-steps` 覆盖输入的全部矩阵（旧mooncake为87个）（首次可减少 warmup/iterations 做正确性；正式计时应增加外层 timeout）。当前每一步单独保留四轮 ABBA，不把步骤拼成不同矩阵。

- 默认 BF16 stride=10240；MXFP8 stride=5312，后者由 5120 data bytes＋160 scale bytes 向上对齐64。记录前16字节覆盖为测试标签，不另加 header。这里没有量化/解量化；dtype 只确定传输宽度。
- `--record-bytes` 可指定实测记录宽度，但必须为64的正倍数，JSON 明确标为 override；旧 288 bytes 不符合本测试对齐约束，不会静默改成另一宽度。若需完整 MoE wire header，应显式指定相应 stride 并报告口径。
- 计时包含 counts、Plan、XN/CKE、payload 与必要自拷贝；准备/上传、oracle 校验、Gloo 汇总和分配不计入。host 时间包含提交＋流同步。
- JSON 保存全部 rank 的原始 samples、矩阵统计、plan/metrics/status，按每轮最慢 rank 汇总 P50，并逐 step 对比 ABBA 两次 direct 和 multipath 的均值。负收益保留。
- 原始计数矩阵改变数据宽度不代表获得了另一份真实 Combine 矩阵，不将该测试称作完整 MoE 或模型时延。

### 4a. 本版性能比较与完整算子回归

先完成第 1、2、2a、3 步，再执行第 4 步的 step0/40、BF16/MXFP8 ABBA；必须保留原始对角线、原始输入 SHA。先不要扩展到 87 步长时间性能测试。新 direct 与 multipath 都使用 CCU 自拷贝重叠，二者之差才是本版多路径净收益。

- 单独比较新旧版本 direct，可评估自拷贝路径改动，但须同机同配置、相近空闲窗口重复；不能把该变化叫多路径收益。
- 如果重做“去对角线”诊断，使用另一份文件和输出，明确标记消融；不能当真实矩阵结果。比例搜索改变了，不能继续要求本版 alternate 字节等于旧版。
- 对 step0，默认容量=1000、background=0、只有 L1 候选时，旧二分参考 planner 的 MXFP8 峰值 `4345216 -> 3309760`、BF16 `8376320 -> 6380352`，均 5 条分流、policy=2。新版默认 compact solver 见第4c步，峰值及分流量略有变化，不要求与旧二分值逐字相等。模型下降不是硬件加速承诺。硬件 catalog 有 helper 时走通用策略。
- 需要 profiler 区分计数、规划、XN 发布、本地拷贝、远端完成等待。CCU 图已按“远端发起→本地 grouped copy→远端完成等待”编排；只有硬件时间线才能验证重叠程度，二者仍共享部分 HBM/IO 资源。
- 当前分支重编译后，继续执行 `FUSED_VALIDATION.md` 第 2、3、4、5 步，覆盖 BF16/BF16、MXFP8/BF16、计数复用开关、错误传播与100轮。**不要执行该文档第1步切回旧分支**。当前注册是3个 profile，完整 Dispatch/Combine 仍各启动1个 CCU profile＋1个AIV kernel。

### 4b. Planner 开销三组对照（本轮重点）

本版保留 CCU 自拷贝重叠和 `--planner-ablation`，默认使用第4d步的 register32 compact planner，符合条件时由自动检查启用。先按第1、2、2a、3步完成编译和正确性；本轮可直接做本节，不必先跑第4步的87步性能测试。CANN使用工作容器现有9.3.0，不降级。

| 组别 / JSON policy | 资源规划 | 发布给 CCU 的 payload |
|---|---|---|
| A / `direct` | 跳过多路径搜索，保留必要计数/偏移计算 | 全 direct |
| B / `plan_only` | 与 C 相同的完整 planner | 丢弃分流选择，保持总字节，全部 direct |
| C / `multipath` | 完整 planner | 使用 planner 的 direct/alternate 分流 |

三组都使用同样的计数交换、CCU 自拷贝、远端传输程序、XN字段数和两次gate；B不做第二次Plan或重建整个资源矩阵，仅在命令发布时覆盖分流选择。此模式仅用于矩阵诊断，不作为生产算子策略。

**先做 B 模式双卡短回归：**

```bash
unset HEP_DEBUG_WAIT_POLLS
timeout --kill-after=10s 300s torchrun --standalone --nproc_per_node=2 matrix_bench.py \
  --steps fixtures/matrix_2rank.json --all-steps --dies 0,0 \
  --dtype bf16 --width 256 --warmup 2 --iterations 3 --planner-ablation \
  --output logs/matrix_planner_2rank_smoke.json
```

本模式按 A→B→C→C→B→A 六轮执行，每轮仍做一次预检；上述四步最终 sequence=288。每轮检查全字节结果，B 的 `plan_calls=1`、发布分流量为0；C与B的候选峰值、策略、分流字节/流数必须一致。全零矩阵中B也执行Plan，但可合法没有分流。通过后用第3步EP8短命令追加 `--planner-ablation`、另设输出文件，先验证step0/40（此时sequence=144）。

**再做 EP8 性能对照：** 环境变量 `MATRIX_STEPS`、`DIE_MAP` 按第3步设置。输入用原始矩阵，保留对角线。卡空闲且没有Pod干扰时执行：

```bash
timeout --kill-after=15s 1800s torchrun --standalone --nproc_per_node=8 matrix_bench.py \
  --steps "$MATRIX_STEPS" --step 0 --step 40 --dies "$DIE_MAP" \
  --dtype mxfp8 --width 5120 --enable-l1 --warmup 10 --iterations 100 \
  --planner-ablation --output logs/matrix_planner_mxfp8_r1.json
```

BF16重复一次，改 `--dtype bf16` 和输出名；两种dtype至少各重跑一次独立进程，输出后缀 `r2`，保留不同窗口结果，不合并成“确定收益”。如果要复核去对角线结果，使用明确命名的另一份消融文件，保持56个非对角元素不变，三组使用同一文件，不能与原始矩阵的组交叉相减。

脚本在计时外汇总全部rank，先取每个样本最慢rank，再求每轮P50，再平均同策略两轮P50。JSON `comparisons` 自动给出：

| 字段 | 公式 | 正值含义 |
|---|---|---|
| `planner_increment_us` | B−A | 在线规划及其伴随处理增加耗时 |
| `routing_increment_us` | C−B | 采用分流后反而更慢；负值表示传输侧净改善 |
| `net_increment_us` | C−A | 最终多路径劣化；负值表示最终净收益 |
| `host_*_increment_us` | 同上，使用Host时间 | 包含提交与同步的对照 |

它们是端到端消融差值，不是纯AIV指令时间。B−A包含规划的关键路径影响和少量发布选择开销；C−B包含路径变化、CCU额外操作和资源竞争。不能据此断言缓存、DDR或某条物理链路的根因；若差值接近波动，保留不确定结论，必要时再做device时间线。

**候选计划与实际命令必须分开报告：**

- `metrics_scope=planner_candidate`：B/C 的 metrics 含预测峰值、候选分流量；B可能 `plan_accepted=1`，并不代表实际分流。
- `plan_scope=published_commands`：`plan` 从设备读回实际发布的选择，`alternate_bytes` 是其汇总。B必须为0；C与其候选分流量一致。
- `rank_runs[rank]` 和逐 rank 日志里的 `planned_alternate_bytes` / `published_alternate_bytes` 都是该 rank 的量。rank0=0 不代表全机不分流。聚合 `runs[]` 的 `planned_alternate_bytes` 与 `alternate_bytes` 均汇总所有 rank，标记 `traffic_scope=sum_all_ranks`；B的前者可非零、后者必须为0。

返回实际SHA、输入SHA256、完整JSON、各step/dtype的A/B/C P50及三个差值、B/C候选一致性和B零发布分流检查结果。若注册/字节校验/同步失败，停在该步骤并保留API、rank、die、trace，不继续计性能。先完成这四个step×dtype组合，不需要扩展87步。

### 4c. 第一版 Compact planner（7eba4f75；当前版本对照见4d）

本节记录7eba4f75的第一版优化与历史数据。当前默认是4d的新后端；加 `--compact64-planner` 可选择本节的64位算法，标记变为 `solver=sorted_waterfill64`。

第一版优化保持计数、gate、XN 发布和 CCU payload 程序不变，不把小流量强制退回 direct 来掩盖 planner 成本。优化包括：

- 初始化时检查不可变的拓扑形状，缓存本物理节点的 rank 和 L1 路径索引；不会把每轮流量/规划移到 CPU。
- AIV core0 每轮读取当前矩阵与 background，在 1120 字节 UB 工作区中计算；每个端口最多排序7条机内流，一次前缀扫描求水位，取所有 TX/RX 和无 alternate 边的共同下界。取消8轮 HBM二分试算及反复整张 choices/loads 重建。
- 当前容量=1000时按64B量子求解；固定跨机 TX/RX 与外部背景都计入。仍比较 direct、固定半分和动态注水，只有本机全局模型峰值严格下降才接受。非对齐背景最多引入一个64B水位量子，CPU对照要求不劣于 direct/half，且不超过旧参考峰值+63B。
- 最后仅写本 rank 需要发布的 choices；对齐的 Path/Choice/PlanStats 改为字段宽度读写，避免逐字节 HBM访问。

快速路径适用于**每物理节点最多8卡、独立L0 direct + 共享L1 TX/RX、容量均为1000**。EP8单机与EP16/32/64/128多机均可启用，节点不必连续编号。节点更大、helper候选、非均匀容量或极大背景预算会回退到原参考规划器，保持功能；这些回退情形尚不承诺10µs。UB固定预留 `[32768, 32768+sizeof(FastWork))`，当前pack/merge不用UB；以后向量化时必须避免复用该区间。

**验证顺序：** 第1步编译 → 第4b双卡短回归 → 第3步EP8短回归追加 `--planner-ablation` → 第4b的step0/40、MXFP8/BF16性能。纯L1配置要求8个rank均有 `HEP_PLANNER_PROFILE compact_l1=1 node_ranks=8 solver=sorted_waterfill`（中间可能有其他字段）；否则先保留日志说明为何没有启用，不能把通用 fallback 结果当作 compact 性能。

在同一提交、相近空闲窗口，重复上述性能命令并追加 **`--reference-planner`**，输出改为 `logs/reference_planner_<dtype>_r1.json`；默认新版本输出 `logs/compact_planner_<dtype>_r1.json`。参考模式应打印 `compact_l1=0 reference_requested=1`。推荐独立进程顺序 compact→reference→reference→compact，输出r1/r2，全部保留原始对角线。每个进程内部仍为 A/B/C/C/B/A，B/C必须同候选；**不同 solver 的候选无需完全相同**。此参考模式包含本次通用字段访存优化，不能称为旧提交的逐指令复现。

验收报告列每个 step/dtype/solver 的 A/B/C event P50、B−A、C−B、C−A、两轮重复差异以及全rank计划/发布分流量。目标是 compact 的 **B−A <10µs** 并改善 C−A；不能用CPU结果代替这一验收，也不能把B−A称作纯Plan指令周期。若A基线在不同进程显著漂移，应重测空闲窗口；若B−A仍超标，报告原始结果并用device profiler区分PreparePlan、求解与命令发布，不宣称达标。

开发侧服务器Docker CPU结果（单核、每模式7批×1000次，取批均值中位数）：

| 输入 | 参考 B−A | Compact B−A | 模型 after 参考→compact |
| --- | ---: | ---: | --- |
| EP8 step0 MXFP8 | 6.93µs | 0.73µs | 3309760 → 3307648 |
| EP8 step40 MXFP8 | 8.39µs | 0.91µs | 17665856 → 17592640 |
| EP8 step0 BF16 | 6.93µs | 0.73µs | 6380352 → 6376128 |
| EP8 step40 BF16 | 8.40µs | 0.91µs | 34054784 → 33913472 |

复现命令：`g++ -std=c++17 -O2 -Wall -Wextra -Werror benchmark_planner_cpu.cc -o build/benchmark_planner_cpu && ./build/benchmark_planner_cpu`，在服务器Docker执行。脚本EP8矩阵来自提供的step0/40；EP32只是四份机内矩阵+每条跨机边1条记录的构造负载，测得增量约15.5–17.3µs→1.0–1.2µs，**不是EP32真实流量收益，也不是AIV时间**。

### 4d. Register32 planner：继续压缩求解与计划写入

7eba4f75上卡结果已收到：MXFP8 step0/40的B−A为26.48/24.83µs，BF16为17.66/11.11µs。它们都未达到10µs目标；不能将CPU时间或模型峰值改善作为达标证据。本节是下一轮实现和验证。

**本次变化：**

- 将对齐流量转换为64B量子的32位整数，8输入固定比较网络在标量寄存器上排序；前缀求水位使用常数除数，取消旧版UB插入排序和动态64位除法。输入中的self位置为0，不参与远端分流。
- 合并读取输入和半分候选的负载统计，减少矩阵遍历；本rank机内choice直接写最终结果，去掉“先写direct再覆盖分流”的重复HBM写入。不同rank仍使用相同全机矩阵动态求解，不把流量计划预制到Host。
- 数据路径、CCU注册图、计数交换、gate、XN槽位与自拷贝重叠保持一致。direct/half/dynamic选择规则不变；可表示范围内，新32位与上一版64位compact应得到**逐字节相同的计划和模型统计**，不是以牺牲分流质量换时间。
- 每条流及每端口固定预算上限为 `0x0fffffff × 64` 字节（约16GiB）。超过上限自动用64位compact；不满足共享L1拓扑条件仍用reference。固定预算包含跨机流量与背景，非64B对齐背景保留真实字节偏差。整体仍支持每节点≤8卡的EP8/16/32/64/128；总工作区2112B，UB预留位置仍从32768开始。

开发侧已在服务器 `cam_lyw_92` 完成CANN编译/ABI、CPU Dispatch/Combine payload oracle、32/64位计划一致性及ASan/UBSan检查。CPU端口测试含20256组网络/边界输入，整图覆盖97组单/多机配置。CPU同构建对照（单核、7批×1000次，批均值中位数）：

| 输入 | compact64 B−A | register32 B−A |
| --- | ---: | ---: |
| EP8 step0 MXFP8 / BF16 | 0.736 / 0.735µs | 0.489 / 0.489µs |
| EP8 step40 MXFP8 / BF16 | 0.901 / 0.899µs | 0.494 / 0.497µs |
| EP32 构造输入（各case范围） | 1.038–1.202µs | 0.774–0.779µs |

EP32仍是4份EP8矩阵加固定跨机记录的构造输入。以上是CPU算法时间，**不是AIV性能或EP32实测收益**。`benchmark_planner_cpu.cc` 可复现。compact64保留旧求解算法，但共享本次去重写入和诊断框架，不是旧提交的逐指令复现。

**执行顺序（CANN9.3，无需降级）：**

1. 按第1步重编译。要求 `FAST_PLAN_PASS register32_exact=1`、`COMPACT_DISPATCH_COMBINE_PASS`、`CCU_GRAPH_ABI_PASS`、`ABI_CHECK PASS`、`BUILD PASS`。CPU测试比较32/64位的choices、峰值和metrics，并覆盖超范围回退；不能替代NPU测试。
2. 按第4b双卡短回归，再按第3步EP8短回归追加 `--planner-ablation`（两种dtype）。纯L1 EP8应打印 `compact_l1=1 solver=register_waterfill32 profile_ticks=0`（字段间可有其他内容）。如实际回退应如实报告，不计入快速路径验收。
3. 按第4b的step0/40、MXFP8/BF16性能命令，不带profile参数，保存 `logs/register32_<dtype>_r1.json`。然后同一构建、相同参数加 **`--compact64-planner`** 保存 `logs/compact64_<dtype>_r1.json`，应打印 `solver=sorted_waterfill64`。建议进程顺序32→64→64→32，输出r1/r2。需要参考算法时仍可单独用 `--reference-planner`，它和compact64开关互斥。
4. 对照两后端的每rank、step、B/C轮：`model_peak_before/after`、`half_split_peak`、`selected_policy`、`node_alternate_flows`、`relay_bytes/flows`及实际 `plan` 必须相同。B发布量=0、C发布量=候选量、完整字节校验仍必须通过。**新32与旧64应完全相同；与reference不要求相同。** 当前step0/40模型after应仍为：MXFP8 3307648/17592640，BF16 6376128/33913472。
5. 报告各dtype/step的A/B/C event P50、B−A、C−B、C−A及两次独立进程波动。目标仍是四项B−A均<10µs且C−A改善；没有上卡数据前不宣称达标。

**若仍超标，做独立的设备分段诊断，不扩跑87步：**

沿用第3步设置的 `MATRIX_STEPS` 和 `DIE_MAP`：

```bash
timeout --kill-after=15s 600s torchrun --standalone --nproc_per_node=8 matrix_bench.py \
  --steps "$MATRIX_STEPS" --step 0 --step 40 --dies "$DIE_MAP" \
  --dtype mxfp8 --width 5120 --enable-l1 --warmup 2 --iterations 10 \
  --planner-ablation --profile-planner --output logs/register32_ticks_mxfp8.json
```

再加 `--compact64-planner` 输出 `logs/compact64_ticks_mxfp8.json`；BF16同样重复。初始化 `profile_ticks=1`。profile JSON的 `status=DIAGNOSTIC`，不可把其中event P50混入前面的性能验收。不开profile时不读SYS_CNT、不增加诊断边界屏障、不逐轮回读计时。

每rank每轮的 `plan_timing_samples` 保存9字段（名字见顶层 `plan_timing_fields`）；`plan_timing_summary.p50_ticks` 给出：

| 区间 | 含义 |
| --- | --- |
| prepare | PreparePlan：错误/容量检查、offset计算 |
| load_setup | 初始化本rank直达项（若需要）、读取矩阵/背景、构建求解输入；32位路径含半分候选统计 |
| solve | 注水水位与候选比较；64位路径包含半分统计，reference包含其全部路由求解 |
| commit | 写最终choices和统计；64位还含统计分流数 |
| plan_total | prepare至最终计划写完 |
| publish | 读choices、写调试副本、XN命令/错误/self参数、发payload gate |
| payload_wait | gate发布至Await返回，含CCU进度等待 |

字段为**设备SYS_CNT原始ticks**，不是CPU周期或µs；每段含边界屏障开销。`engine_ids`：0=direct/error，1=reference，2=compact64，3=register32；phase应为1。需要µs时，先从该机运行时/官方资料核实SYS_CNT频率，再传 `--timer-hz <已核实频率Hz>`，不猜频率。不同rank不能用绝对tick互相相减，只比较各自时长。profile逐轮回读发生在event计时外，但仍会改变下一轮节奏，故仅用于定位。

优先返回完整JSON和每rank的分段ticks，尤其是每轮event最慢rank；不要仅看rank0。32/64的load_setup/solve划分有上述差异，可直接比较plan_total与publish。由此区分求解成本、准备/写入成本，以及B−A中来自同步和关键路径变化的部分。若编译、注册、字节或计时单调性校验失败，保留具体日志停在该步骤，不继续计性能。

## 本版实现与证据边界

`Plan()` 现在只规划，不复制本地 payload。AIV 向 XN 发布 self 段地址和分组参数；CCU 先发所有远端 direct/alternate 写，再使用旧 EP8 同样的 8×32KiB `LoopGroup` 执行本地 HBM→MS→HBM，最后等待远端完成。所有 payload，包括 self，都受全 rank 错误握手保护；Done 仅在本地和远端均完成后发布。每阶段增加7次 self 命令 XN 写入，peer XN 数量不变，Host 下发、计数和 gate 轮次不变。relay 中转仍不落 helper HBM，本地输出复制不属于 relay staging。

共享 L1 默认使用第4d节的寄存器32位注水（超范围回退64位compact）；参考模式保留最多8轮二分＋最终重建，非均匀容量也沿用参考模型。两者比例均逐流动态确定，包含跨机固定流量及背景。含 helper 的一般图继续使用有界贪心目标搜索，不声称全局最优。最终方案不劣于 direct 与固定半分模型基线；这不保证实际时延改善，实际 pgeid 容量仍未校准。

开发侧只有 CPU 和 CANN9.2 编译环境，没有 NPU；CANN9.3 仍必须重新编译、注册和执行以上测试。CPU 覆盖 EP8/16/32/64/128 节点隔离、共享 TX/RX 与背景、缺失候选和 helper 回退、随机容量下与精确模型的差距、self 分组/尾部/大于2GiB参数；这些不能替代硬件执行。

## 历史修复与证据边界

5ff2ad2 的问题包括：缺失 metadata 实际交换、epoch 固定为0、状态未重置、recordBytes 被忽略、DEVICE payload 被当作 HOST memcpy、每轮关闭后继续复用 handle、未调用接收 oracle、仅保存 rank0 耗时，以及缺少 ACL 同步 ctypes 指针类型。已分别修复，删除了错误的“矩阵反推专家路由” benchmark 分支。

启动顺序恢复为 CCU先挂起、AIV后发布；但“先启动 AIV 必然丢 gate”不能只凭源代码证明。本修复使用生产共同的两次握手，而不是只调整 launch 顺序。开发侧无 NPU，仅完成 CANN9.2 编译/ABI、CPU 数值及矩阵回归；CANN9.3 上机仍须按上述步骤验证，不能宣称超时已实测消除。

离线附加检查：新矩阵 CPU 回归覆盖 world=2/8/17/32、stride=64/320/512/5312/10240，以及连续变更计数；同一测试已在 ASan/UBSan 下通过。Python 全字节 oracle、解析拒绝非法输入、宽度计算和最慢 rank ABBA 汇总共4项通过。以上不替代 CCU/NPU 运行证据。
