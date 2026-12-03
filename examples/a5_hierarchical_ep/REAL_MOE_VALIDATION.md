# f3long 真实路由：完整 Dispatch + Combine 性能

> 新的真实路由、自动选择原生基线及持久化上下文测试，请执行 [MOE_NATIVE_REPLAY_VALIDATION.md](MOE_NATIVE_REPLAY_VALIDATION.md) 第 1–4 步。本页保留为旧版隔离/强制基线诊断，不再作为本次全量测试入口。

分支 `feature/aiv-payload-pipeline`。本流程调用 **`hep_dispatch_v2` + `hep_combine`**，
不是 `matrix_bench.py` / `hep_matrix_run`。比较同一向量化实现的 direct 与 multipath，
保留 CCU 通信、IO-die 转发、AIV planner、打包、节点去重、fanout、专家输入复制和加权归并。

输入是随仓库提供的 `fixtures/f3long_mooncake_256/token_routes.zip`（约 17 MiB）。
259 次调用、3,094,123 个真实 token、18,564,738 个专家记录。无须寻找实验机的数据文件。
原始逻辑专家路由的 SHA256 为 `1c1c0ed89df01667fb602921cbbf987617cc12d942ca29ffe56f6af78404b796`；
归档 SHA256 为 `fa567e07d1f0a50b5a5e92815ee43cd547b108e61943ea68697e69147ce7b89a`。
每个 token 的六个专家选择、源 rank、顺序、真实数量均保留。使用之前模拟器的 placement
及 EP8→EP32/64 映射；不是把矩阵里的每条专家记录伪装成一个独立 token，也不证明原部署的 EPLB placement。

各 rank 的 token 数可以不同、可以为零。`hep_set_local_tokens` 在首次 Dispatch 前设置实际数量；
`create.tokens` 仅作为各 rank 相同的地址索引/分配上限。空 rank 仍参加所有通信，不生成补齐流量。
容量按每阶段真实记录上界计算；Combine 的索引仍使用全局共同上限。每个调用新建上下文，
初始化和分配不计时，同一调用的 warmup/测量复用上下文、计数缓存与缓冲区。

计时边界与此前 `benchmark_fused.py` 一致：**预量化输入 → 完整 Dispatch → 完整 BF16 Combine**。
MXFP8 输入及 E8M0 scales 在计时前生成；不含输入量化、router、专家 GEMM、为 GEMM 做的额外专家排序、
分配或正确性 oracle。激活值、路由权重、专家输出为合成数据，token 数与 top-k 路由是真实数据。
这是完整 Dispatch/Combine 算子性能，不是完整模型 prefill 时间。
若要和 vLLM 原生 AllToAllV 比较，继续使用 `VLLM_BASELINE_VALIDATION.md` 的匹配边界，
不能直接把本报告与含量化、专家排序及 Python 集成开销的报告相除。

## 1. 拉取、编译和数据审计（无卡可执行）

保留未提交修改；在干净工作区刷新显式远端 ref，不覆盖 DeepSeek 的本地工作。

```bash
git fetch origin +refs/heads/feature/aiv-payload-pipeline:refs/remotes/origin/feature/aiv-payload-pipeline
git switch feature/aiv-payload-pipeline
git merge --ff-only origin/feature/aiv-payload-pipeline
git rev-parse HEAD
cd examples/a5_hierarchical_ep
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh
mkdir -p logs/real_moe
BUILD_DIR="$PWD/build_vector" HEP_PAYLOAD_IMPL=vector bash build.sh 2>&1 | tee logs/real_moe/build.log
python3 real_moe_routes.py 2>&1 | tee logs/real_moe/routes_audit.log
```

使用 `yuanwen_dsk` 的 **CANN 9.3.0**，不降级，不混用 9.2 头文件。
需看到 `RAGGED_MOE_CPU_PASS`、`PAYLOAD_PIPELINE_CPU_PASS`、`ABI_CHECK PASS`、`BUILD PASS`；
审计需 `REAL_MOE_ROUTES_PASS calls=259 tokens=3094123 records=18564738 matrix_checks=777`。
777 项是每个调用恢复后的专家记录矩阵，逐项匹配已提交的 EP8/32/64 矩阵。
实际 CCU wire 矩阵仍由 Dispatch 去重、fanout 等阶段生成，不要求其等于未经去重的专家记录矩阵。

## 2. EP8 真实输入冒烟：两个 dtype、空 rank 和满负载

沿用已验证的 NIC/IP 设置及 `HCCL_OP_EXPANSION_MODE=CCU_SCHED`，确认 8 卡空闲。
先完成过 `PAYLOAD_PIPELINE_VALIDATION.md` 的向量化双卡/EP8 正确性步骤，再跑下面命令。
本组默认 4 个 AIV block；纯 L1，不带 helper manifest，避免与此前 register32 微基准切换 planner。

```bash
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset HEP_REFERENCE_PLANNER HEP_COMPACT64_PLANNER HEP_PROFILE_PLAN HEP_DEBUG_WAIT_POLLS HEP_DEBUG_CCU_BUILD
for dtype in bf16 mxfp8; do
  python3 real_moe_suite.py --steps 0 243 --dtype "$dtype" \
    --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 4 --combine-aiv 4 \
    --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 2 --iterations 3 \
    --output-dir "logs/real_moe/smoke_${dtype}"
done
```

索引 0 = call42，token 数 `[0,0,0,0,0,927,926,0]`；索引 243 = call285，
`[3083,3095,3127,3137,3151,3143,3142,3139]`。不是此前旧 87 步文件中的 step0/40。

每轮 ABBA 的每个 rank 必须有 `HEP_REAL_MOE_CORRECT`，每个 dtype 末尾 `REAL_MOE_SUITE_PASS`。
日志需 `HEP_PAYLOAD_PROFILE impl=vector`、`HEP_LOCAL_TOKENS actual=... bound=...`；
保留 `HEP_PLANNER_PROFILE`，预期纯 L1 的快速 planner，而非 helper reference 回退。
正确性先校验 Dispatch 原始字节、scales、专家 ID 和重复次数，再校验 Combine 加权结果；
最后一个计时样本结束后再次校验。全在计时区外。该组每个上下文 sequence 应为 `(1+2+3)*7=42`。
不强制每个真实调用都分流，合法零分流仍纳入总体性能，不筛掉负收益调用。
失败即停，保留实际 SHA、命令、rank、日志、卡占用情况，不通过补假 token/改矩阵绕过。

## 3. 全部 259 次真实调用的完整算子性能

第 2 步通过后执行。每次调用均使用 ABBA（direct、multipath、multipath、direct），
每轮 10 次 warmup + 100 次测量；Dispatch/Combine、pair、host_pair 均保留逐 rank 原始样本。

```bash
for dtype in mxfp8 bf16; do
  python3 real_moe_suite.py --all-steps --dtype "$dtype" \
    --dies 0,0,0,0,1,1,1,1 --width 5120 --dispatch-aiv 4 --combine-aiv 4 \
    --library "$PWD/build_vector/libhierarchical_ep.so" --warmup 10 --iterations 100 \
    --output-dir "logs/real_moe/full_${dtype}" --resume
done
```

`--resume` 只复用相同代码、库、归档和配置签名的已完成调用；更新代码/库/核数需换目录。
也可先用 `--steps 0 243` 跑相同 10/100 配置，再对同一目录 `--all-steps --resume` 补齐。
中断时检查当前子进程是否已退出，勿并发启动两份 suite。卡被抢占或报错时不把该调用当作测量结果；
保留日志、将无效的当前 `step_NNNN.json` 移至单独诊断目录后重试。已完成有效调用不用重测。
每个调用独立进程初始化，所以整套墙钟时间会明显大于计时样本总和。

## 4. 看哪些结果、如何报告

查看 `logs/real_moe/full_{mxfp8,bf16}/summary.json`：必须 `status=COMPLETE`、
259 个 `completed_steps`、`total_tokens=3094123` 才能称“全部真实负载结果”。
每个 `step_NNNN.json` 保存输入身份、实际 rank token 数、代码/库 hash、ABBA 原始样本、计划和分流量。

- 主要结果：Dispatch、Combine、pair 各自的累计 P50 时间及 `latency_reduction_pct`。
  先对每次调用按最慢 rank 统计 ABBA P50，再分别累加 direct/multipath，最后求总体降幅；
  **不直接平均 259 个百分比**。
- 附带每调用分布、改善调用数、`calls_with_no_alternate`，保留退化和零分流调用。
- 真实回放与合成 t256、纯通信微基准分别报告，不混成同一收益。
- 若全部仍无净收益，保留负结果，分析打包/归并与 planner；不改输入以追求正收益。

多机后续可直接以分布式 `torchrun` 启动 `benchmark_fused.py --route-archive ... --route-step N`，
设置正确 world、各 rank dies、每机 8 卡的 groups/nodes；归档支持 EP8/16/32/64 的模拟器扩展映射。
本单机 launcher 仅启动物理 EP8；CPU EP32 矩阵/算子校验不代表跨机硬件验证。

当前开发机证据：服务器 Docker 中编译、CPU 非均匀/零 token 算子 oracle、恢复矩阵审计通过。
开发机无卡；9.3 上的首次运行和上述性能尚待 DeepSeek 验证，不预报收益。
