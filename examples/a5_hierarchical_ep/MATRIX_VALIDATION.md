# 真实矩阵通信入口：修复 5ff2ad2 后的验证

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

要求原有 CPU、GLOBAL_PLAN、ABI、BUILD PASS，并新增 `MATRIX_CPU_PASS`、4 项 Python matrix tools 测试通过。必须原地重编译 host/device 两个库；内部 Config 扩展了 raw stride，旧二进制不能混用。三个 CCU profile 分别独立注册，标记 `kernels=3`，其中 matrix profile 复用生产 builder，仅 `stages=1`；正式 Dispatch/Combine 仍各自一次 AIV＋一次 CCU 执行。

## 2. 双卡短回归：零流量、非对称、自发自收、空发送 rank

先确认卡空闲，物理卡 0/1 及 die 映射须按现场核对：

```bash
timeout --kill-after=10s 180s torchrun --standalone --nproc_per_node=2 matrix_bench.py \
  --steps fixtures/matrix_2rank.json --all-steps --dies 0,0 \
  --dtype bf16 --width 256 --warmup 2 --iterations 3 \
  --output logs/matrix_2rank_smoke.json
```

同一个 handle 完成所有矩阵及四个 ABBA 轮次，每轮更换 payload 标签，计数/输出准备在计时外。每次调用 sequence 严格 +2；每轮都强制预检一次，因此总调用数为 `矩阵数 × 4 × (1 + warmup + iterations)`。上述命令最终 sequence=192。要求所有 `HEP_MATRIX_RUN_PASS` 及最终 `HEP_MATRIX_BENCH_DONE`。

每次只上传本 rank 的行计数；CCU 在计时区间内汇齐完整矩阵，不能改成 Host 上传全矩阵来规避协议。source-rank 顺序的接收区按完整字节校验，包含记录源/目的/序号、标签和非零尾部，不仅校验目的 rank。

若超时，先用独立进程加 `HEP_DEBUG_WAIT_POLLS=100000` 重跑最短用例，保留两个 rank 的 `HEP_WAIT_TRACE`；随后可用 1000000 复核。matrix 的 AIV phase=DispatchExpand(1)，CCU 内部 phase=0，属预期。每次先等 counts gate，再等 payload gate；期望 epoch 连续 1/2、3/4……。失败后终止该测试进程，不 close/reuse 超时 handle，不继续 EP8/性能。

## 3. EP8 真实矩阵冒烟与复用

输入原样为 `steps_mooncake_k256.json`：87 步、每步 64 项。现场已报告 SHA256 `671ef2744ef4c3e9c5f4e8e7526b66c56e31779b69286f9521c47a809644bbe1`，总记录 13,743,918；脚本保存实际 SHA，差异须说明，不能聚合/归一化/重建专家路由。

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

## 4. 正式性能

关闭 `HEP_DEBUG_WAIT_POLLS`，卡空闲时执行：

```bash
unset HEP_DEBUG_WAIT_POLLS
timeout --kill-after=15s 1800s torchrun --standalone --nproc_per_node=8 matrix_bench.py \
  --steps "$MATRIX_STEPS" --step 0 --step 40 --dies "$DIE_MAP" \
  --dtype mxfp8 --width 5120 --enable-l1 --warmup 10 --iterations 100 \
  --output logs/matrix_mxfp8_selected.json
```

BF16 重复一次，使用不同输出文件。先完成代表步骤，再用 `--all-steps` 覆盖全部 87 步（首次可减少 warmup/iterations 做正确性；正式计时应增加外层 timeout）。当前每一步单独保留四轮 ABBA，不把步骤拼成不同矩阵。

- 默认 BF16 stride=10240；MXFP8 stride=5312，后者由 5120 data bytes＋160 scale bytes 向上对齐64。记录前16字节覆盖为测试标签，不另加 header。这里没有量化/解量化；dtype 只确定传输宽度。
- `--record-bytes` 可指定实测记录宽度，但必须为64的正倍数，JSON 明确标为 override；旧 288 bytes 不符合本测试对齐约束，不会静默改成另一宽度。若需完整 MoE wire header，应显式指定相应 stride 并报告口径。
- 计时包含 counts、Plan、XN/CKE、payload 与必要自拷贝；准备/上传、oracle 校验、Gloo 汇总和分配不计入。host 时间包含提交＋流同步。
- JSON 保存全部 rank 的原始 samples、矩阵统计、plan/metrics/status，按每轮最慢 rank 汇总 P50，并逐 step 对比 ABBA 两次 direct 和 multipath 的均值。负收益保留。
- 原始计数矩阵改变数据宽度不代表获得了另一份真实 Combine 矩阵，不将该测试称作完整 MoE 或模型时延。

## 修复与证据边界

5ff2ad2 的问题包括：缺失 metadata 实际交换、epoch 固定为0、状态未重置、recordBytes 被忽略、DEVICE payload 被当作 HOST memcpy、每轮关闭后继续复用 handle、未调用接收 oracle、仅保存 rank0 耗时，以及缺少 ACL 同步 ctypes 指针类型。已分别修复，删除了错误的“矩阵反推专家路由” benchmark 分支。

启动顺序恢复为 CCU先挂起、AIV后发布；但“先启动 AIV 必然丢 gate”不能只凭源代码证明。本修复使用生产共同的两次握手，而不是只调整 launch 顺序。开发侧无 NPU，仅完成 CANN9.2 编译/ABI、CPU 数值及矩阵回归；CANN9.3 上机仍须按上述步骤验证，不能宣称超时已实测消除。

离线附加检查：新矩阵 CPU 回归覆盖 world=2/8/17/32、stride=64/320/512/5312/10240，以及连续变更计数；同一测试已在 ASan/UBSan 下通过。Python 全字节 oracle、解析拒绝非法输入、宽度计算和最慢 rank ABBA 汇总共4项通过。以上不替代 CCU/NPU 运行证据。
