# 本机全局目标与固定半分候选（2026-12-02）

替换逐流局部改进：在同一物理节点内联合分配，比较全 direct、实际目录固定 50% 候选及最多六个目标。只有完整计划严格降低本机资源峰值才采用；不能比固定半分候选更差。跨机固定流量及背景计入本机 TX/RX，远端其他节点的瓶颈不否决本机改善。不新增 kernel、metadata 轮次或 gate。

CPU 模型覆盖 EP8/16/32/64/128、两方向、共享 L1、动态 helper、固定跨机负载、背景预算、随机资源和字节守恒。无背景七条等量 hot 流的模型峰值降幅为 12.5%，不是硬件收益。已在无卡 `cam_lyw_92` / CANN 9.2 完成全构建、ABI 检查、目标 dtype CPU suite、GLOBAL_PLAN_SUITE；新规划测试另经 ASan/UBSan 通过。Python 语法与 shell 语法检查通过。未执行本版 NPU 测试。上卡步骤见 FUSED_VALIDATION 第 4b；CANN 9.3.0 无版本限制。

当前及旧 EP8 graph 路径均使用共享聚合端点，代码不提供独立成员端口选择；不要求 hot 的性能收益。模拟器 MoonEP 50%/50% 档的 16.01%/15.74% 使用独立端口和流水假设，不构成当前实现的实测保底。后续以 spread 和真实路由为性能重点；真实路由适配尚未包含在本次提交。

旧记录中的 25%/50%/75% 逐流策略仅描述历史版本。

# 本组首副本归属与 hot L1（2026-12-02）

用户报告 `4f3cadc` 已在硬件完成至文档第 6 步，spread 出现分流，hot alternate_flows=0。源码确认问题在路径搜索之前：旧本组 primary 也取首个专家 rank，hot 的跨卡 payload 位于 DispatchPrimary/CombineReturn，而 NeedsMultipath 只允许 DispatchExpand/CombinePrimary；后两阶段只剩自拷贝。L0 有向 rank 对资源与 L1 TX/RX 资源在 Catalog 中分开编号，不能把零分流归因于它们使用了同一资源。

只读对照旧 `feature/a5-ccu-single-port-l1-alltoall`：其 EP8 EID 目录将 L1 作为独立候选，L0/L1 probe 在同一源/目的数据流中分段并发；该结构没有当前两阶段 primary 归属造成的限制。旧 `feature/a5-ccu-ep8-bottleneck-alltoallv` 的 Host planner/fast selector 也直接接收源/目的矩阵，不能直接等同当前分阶段输入。以上源码对照不是旧版性能复测。

本轮标量与多核 PrepareDispatch 都将目标为本组的 primary 设为源 rank；其他组仍取该 token 的首个选中专家 rank。不依赖固定 EP size，不增加 planning 阶段、kernel 下发或 gate。不改变远端组去重、Combine 计数转置及两轮 BF16 舍入结构；独立 oracle 更新 primary 对应的组归属。测试支持 `--pattern hot`，可在全程 hot 的数值校验中强制检查分流。

无卡 cam_lyw_92 / CANN 9.2 完整 build.sh 已通过，日志 `/home/liuyuanwen/profiling/hep-fused-build/build_hot_primary.log`；包含 CPU EP8/EP32 hot、BF16/MXFP8 payload/scale、反向归并、L1 预算及 direct-only 对照、并行/计数缓存等价、BF16 oracle、AIV/Host 编译、ABI。合成拓扑 hot 用例中 BF16 两方向分流数为 2/3，MXFP8 为 3/3，忙预算和 direct-only 均为 0；这是 CPU 模型结果，不是 NPU 性能数据。Python 与文档 Shell 语法检查通过。新硬件验证见 FUSED_VALIDATION 第 4a，再做第 6/6a；真实 EP32 仍待第 8 步。

新增 EP32 混合路由断言检查 source=0、目的 9/10/1/2/17/18 时，只产生 primary=0/9/17 三份，未给 1/10/18 再发首副本。最终 CPU suite 重跑及 test_core 的 AddressSanitizer/UndefinedBehaviorSanitizer 检查通过，日志 `hot_final_cpu.log`、`hot_sanitize.log`。

范围：group-size=8 的物理 EP8 是本次 hot 性能目标；同物理节点被拆成多个逻辑组时，跨组首副本仍走基础路径。当前贪心 planner 的 25%/50%/75% 比例不能保证多条 hot 流的联合最优；分流非零不代表实际加速。

# 恢复逐项 XN/CKE 发布（2026-12-01）

用户报告 `71fbf55` 双卡 BF16 的有效快照：100K 与 1M、缓存开关均停在 AIV 首阶段 expected=2；CCU phase=1/step=2，多数 seen_epoch=1/done=1，个别为 0。该 CCU 位置在 FullCounts 程序中是第三个 gate 的入口，不能称作“仍在等第二个 gate”。快照与正确阶段推进不一致，根因未证实。

对比 `98ceeef` 的实际 device.cpp，旧版 Publish 对每次 XN/CKE store 都进行写前与写后 Flush；融合版曾把它合并为多次 store 后统一 Flush。本轮恢复旧序列，并添加执行阶段无 peer 通信的本地多轮回显探针，直接复用生产发布/等待函数；探针在一个 AIV 和一个 CCU 调用内测试 1..64 次握手，避免 Host 分轮下发掩盖连续发布问题。

只读核查的 HCOMM `603f6e1` 源码显示 EventWait 的 V1 翻译使用 clearType=1，且变量/事件逐项调用 runtime 获取映射；这不等于已确认现场 9.3 的具体缓存/别名行为。没有增加 gate、删除错误检查或扩大超时来宣称修复。

离线结果：无卡 cam_lyw_92 / CANN 9.2 完整 build.sh 通过，含 CPU routing、并行/计数/通知模型、五项工具测试、BF16 oracle、AIV/Host 编译与包含新探针 API 的 ABI 加载；日志 `/home/liuyuanwen/profiling/hep-fused-build/build_ordered_mmio.log`。Python、Shell 及文档命令语法检查通过。没有 NPU 执行证据；必须在 yuanwen_dsk / CANN 9.3.0 重编译后执行 FUSED_VALIDATION 第 2d 步，不能把此次构建结果当作连续握手或 Dispatch 已修复。

# 首阶段握手固定化（2026-12-01）

新增现场证据（用户提供）：`c385e2c` 双卡 BF16，100K/1M 的有效复测均出现 rank 0 phase=0/expected=1/step=4/peer=1/seen_epoch=1，rank 1 phase=0/expected=2/step=12/peer=0/seen_epoch=1。100K 复用开关结果相同。1M/no-reuse 被占卡、普通 no-reuse 被误杀的用例不作为有效证据。普通运行的 wrapper 退出 0 也不能覆盖日志中的 507046。

核对范围：本机 CANN 9.2 的 SDK 头文件/库；另只读查看上游 HCOMM 源码 `603f6e1bf0d3fc0657e983163e5fa77ae1abcddc` 的 IfBegin/IfEnd/FlushClosablePendingIfs。上游版本不等同现场 9.3；不能仅凭宏静态标签重复就断定分支生成错误，关闭的 pending 上下文会移除。没有直接复现现场设备执行。

候选修正：握手程序在注册时分为 FullCounts 和 CachedCombine 两种固定阶段布局，移除运行时 command 对 metadata/gate 的条件分支；各程序单独注册，共用且复查 XN/CKE 地址，算子每次仍只启动一个 CCU。AIV 流量规划与 helper 选择保持设备侧。文档第 2c 步规定上卡复测顺序。此提交不宣称根因已证实或硬件已恢复。

离线结果：无卡 cam_lyw_92 / CANN 9.2 完整 build.sh 通过，含 CPU routing、并行/计数/通知模型、BF16 oracle、AIV/Host 编译和 ABI 加载；日志 `/home/liuyuanwen/profiling/hep-fused-build/build_static_profiles.log`。Python 与文档 Shell 语法检查通过。尚未执行两个固定 CCU 程序的硬件注册/启动，不把编译证据当成上机通过。

# 流同步超时定位版本（2026-12-01）

现场报告 `17573cc` 已通过 CCU 注册，双卡/EP8 BF16 在同步时返回 507046。现有反馈没有足够证据锁定运行阶段。源码核对表明 PayloadOnly 仍在 Exchange 末尾发一次 gate，CCU 对应只等一次；不能按“缺少 Signal”直接修改协议。

本轮增加可选主机阶段日志及有界 AIV 等待快照；启用时 CCU 额外记录阶段/peer 和收到的 epoch。正常执行的 gate/epoch 次数保持不变。只有拿到现场所有 rank 的 traceback、HEP_HOST_PROGRESS 与 HEP_WAIT_TRACE 才能继续缩小原因；当前不宣称修复死锁。诊断方法见 FUSED_VALIDATION 第 2b 步。

无卡 cam_lyw_92 / CANN 9.2 已完成完整 build.sh：CPU、并行/计数/通知模型、BF16 oracle、AIV 与 Host 编译、ABI 加载全部通过；日志 `/home/liuyuanwen/profiling/hep-fused-build/build_wait_trace.log`。Python 和文档 Shell 语法检查通过。未在 NPU 上执行诊断路径；必须在 yuanwen_dsk / CANN 9.3.0 重编译，不能据此宣称快照一定可取或超时已修复。

# 四通知槽兼容性修复验证（2026-12-01）

现场报告 `354aeb3` 在 CANN 9.3.0 的四个用例中注册失败：`GetLocCkeByIndex index[4] size[4]`，随后 `HcommCcuKernelRegister rc=1`。这属于用户提供的硬件证据；本机没有 NPU，未独立复现。

源码核对确认该版本访问索引 4。修复为只使用 0–3 四槽，地址与错误在槽 2 上分别使用 mask=1/2，接收端一次等待 mask=3；保留所有 rank 错误汇总及 payload 完成握手。不靠增大 notifyNum，也不删除错误传播。官方 API 说明和组合 mask 示例见 README 的通知槽兼容性章节。

新增 `test_channel_protocol.cc`：以四槽 CPU 模型检查两种变量到达顺序、只到一个变量时不能放行、非零/零错误切换、100 次复用、其他槽隔离，以及相同 bit 的两个通知不能作为计数器。该测试不模拟真实 SDK 注册或 CCU 时序。构建集成 `CHANNEL_PROTOCOL_PASS`；现场验证入口为 FUSED_VALIDATION 第 1、2、2a、3a 步。

已在无卡 `cam_lyw_92` / CANN 9.2 工具链重新执行完整 `build.sh`，`CHANNEL_PROTOCOL_PASS`、`CPU_SUITE PASS`、`PARALLEL_SUITE_PASS`、`TORCH_BF16_ORACLE_PASS`、`ABI_CHECK PASS`、`BUILD PASS` 全部通过；日志为 `/home/liuyuanwen/profiling/hep-fused-build/build_notify_fix.log`。新增通知模型以 ASan/UBSan 运行通过；文档 Shell 命令语法检查通过。**未执行真实 NPU 注册与通知握手，修复版仍需在 yuanwen_dsk / CANN 9.3.0 原地编译并按第 2a 步验收。**

# 融合版验证记录（2026-12-01）

代码变更：Dispatch / Combine 独立融合 AIV 入口；每算子 1 AIV + 1 聚合 CCU 启动；仅 Dispatch 阶段 2 / Combine 阶段 1 搜索多路径；Dispatch 计数通过 CCU 交换；Combine 默认复用两阶段计数转置，第一阶段交换 64B/rank 最新预算和错误，第二阶段错误并入地址握手。新增独立的 1/2/4/8/16 AIV 档位、计数开关、扫描脚本与 CSV 汇总。保留 direct-only、阶段 metrics、预分配 C API 性能脚本。默认 dtype 与验收为 MXFP8/BF16、BF16/BF16。

构建环境：原开发机 8.146.225.22 的 cam_lyw_92，`/home/liuyuanwen/profiling/hep-fused-build`，无卡 CANN 9.2 工具链。有卡目标环境是 yuanwen_dsk / CANN 9.3.0；构建代码没有 9.2 版本锁。

本轮验证日志：`build.log`、`sanitizer.log`、`parallel_sanitizer.log`。完整上机流程见 [FUSED_VALIDATION.md](FUSED_VALIDATION.md)。后面的旧记录只描述历史版本，不能用来证明融合版在 NPU 上通过。

## 已完成的离线检查

- `bash build.sh`：目标 dtype 的 CPU 端到端参考回归，含 EP32 4×8；更大和奇数 EP 的 BF16 语义；阶段规划策略、物理节点搜索范围、直连对照、容量和非法输入、L1 TX/RX 与 helper 选择。
- FP8 payload / E8M0 scale 的 bit-preserving transport，尾部宽度和 BF16 分层舍入；200000 个 FP32 bit pattern 转 BF16 与 PyTorch oracle 对照（这是 BF16 编码验证，不是 FP32 算子性能测试）。
- 新增并行工作分配与旧串行参考逐字节对照：全部 1/2/4/8/16 档，BF16/MXFP8、H=65/5120、EP32、奇数 EP、零工作核、三轮变化路由、两种加权模式；计数转置、代际错误、计数漂移以及 Combine 新预算与重算参考一致。输出 `COUNT_CACHE_PASS`、`PARALLEL_SUITE_PASS`。CPU 按顺序调用 workers，不模拟真实 NPU 并发与 cache/barrier。
- 五项拓扑工具测试；AIV bisheng 编译、CCU Host 共享库编译链接、C API 加载，包含新增配置、17 项 metrics 导出；旧 12 项 metrics ABI 保留。
- 目标 dtype 的 CPU 核心以 AddressSanitizer / UndefinedBehaviorSanitizer 运行，检测越界和未定义行为。
- Python 与 Shell 语法检查；性能 CSV 汇总器用合成 ABBA 数据校验三个独立基线和负收益保留（不作为性能测量）。

这些检查不执行真实 CCU 注册与 NPU 程序，也不验证多核 SyncAll/缓存可见性、计数复用的设备控制协议或新 benchmark 的 ACL events 在现场 SDK 上运行情况。新版硬件正确性、多路径实际流量、性能及真实 EP32 均待现场执行。旧版 `98ceeef` 的 EP8 FP32 100 轮通过是用户提供的历史现场证据。

---

# 本次无卡验证记录

日期：2026-11-30。构建位置：`8.146.225.22` 的 `cam_lyw_92` Docker，工作目录 `/tmp/a5_hierarchical_ep`；CANN `/usr/local/Ascend/cann-9.2.0`，目标 `dav-c310-vec`。容器没有可运行的 NPU。

已执行：

1. `bash build.sh`：CPU 全流程回归、拓扑工具单元测试、bisheng AIV 编译、CCU host 共享库编译与链接、ctypes ABI 加载。
2. CPU routing/planning 核心以 `-fsanitize=address,undefined -fno-omit-frame-pointer` 重编译并运行，启用 leak detection；无 sanitizer 报告，退出 0。
3. Python 语法编译、Shell 语法检查，两个拓扑工具的 `--help` 入口。

主要输出：

```text
CORE_PASS world=32 group_size=8 weighted=0
CORE_PASS world=64 group_size=8 weighted=0
CORE_PASS world=128 group_size=8 weighted=0
CORE_PASS world=8 group_size=4 weighted=1
BUDGET_PASS idle/background/cross-node TX/RX/dynamic-helper
SCHEDULE_PASS even/odd/EP32/EP128
CPU_SUITE PASS (routing/planning only; no hardware execution)
Ran 2 tests
OK
ABI_CHECK PASS (no NPU execution)
BUILD PASS /tmp/a5_hierarchical_ep/build
```

其余 CPU 回归包括 EP2/3/8/17、单 rank 分组与非整除分组、独立 top-k 数值 oracle、容量溢出与非法输入传播。拓扑工具测试使用明确标注的合成标识，只验证目录逻辑，不把它们作为硬件 EID。

尚未执行 `test_distributed.py` / `run_ep8.sh` 的 NPU 测试，未得到新算子的多卡带宽、延迟或真实 EP32 正确性结果。上机操作与每层验收条件见 [README.md](README.md)。

## 混合 dtype 更新验证

本轮在同一无卡容器重新编译 AIV / CCU 共享库，检查了新增 `hep_create_v2`、`hep_dispatch_v2`、`hep_record_bytes` 的 ABI 加载，并保留旧 C API 的导出。

新增 CPU 回归通过：

- 六种 Dispatch/Combine dtype 组合，均覆盖 EP8 逻辑 2×4 和 EP32 4×8。
- 同一组状态连续运行两轮，改变路由和 payload，检查 Dispatch→Combine→下一轮 Dispatch 的不同 stride 切换。
- FP8 payload 和 E8M0 scale 逐字节保持，包括任意 bit pattern；宽度 7/32/64/65/128/129，覆盖尾组和 scale 偶数补齐。
- BF16 两级归并使用独立按 rank / primary 聚合的舍入 oracle；另覆盖 already-weighted 输入。
- BF16 全部非 NaN 编码往返，以及 ties-to-even、signed zero、Inf/NaN 边界。
- 与 CPU PyTorch 2.13.0 的 200,000 个随机 FP32 bit pattern 转 BF16 交叉验证通过：`TORCH_BF16_ORACLE_PASS`。
- 扩展后的整套 C++ 测试以 AddressSanitizer / UndefinedBehaviorSanitizer 运行，退出 0，无诊断。
- 更新后的 Python / Shell 语法检查通过。

代表输出：

```text
DTYPE_PASS world=32 group=8 width=128 dispatch=2 combine=1 bytes=256/320
DTYPE_PASS world=8 group=2 width=129 dispatch=2 combine=1 bytes=256/320
TORCH_BF16_ORACLE_PASS samples=200000 (NaN payloads need not match)
ABI_CHECK PASS (no NPU execution)
BUILD PASS /tmp/a5_hierarchical_ep/build
```

这不是官方 NPU 量化算子、多卡 FP8/BF16 通信或模型精度的实测结果。新增的 `run_ep8_dtypes.sh` 尚待有卡机器执行；操作步骤和源码依据见 [DTYPES.md](DTYPES.md)。

## 逐 rank IO die 配置修正（2026-12-01）

用户转交的 DeepSeek 现场报告：`36f111c` 在 `yuanwen_dsk` / CANN 9.3.0 编译通过，双卡（两端本地 die 0）FP32 六轮数值 PASS；八卡配置需要 `dies=[0,0,0,0,1,1,1,1]`，单值 `--die` 无法表达。此报告来自现场，不是本构建服务器的硬件复现。

本次新增逐 rank `--dies`，同步修正 manifest 的源/目的本地 die 独立过滤。在上述无卡 CANN 9.2 容器完整运行 `bash build.sh`：`CPU_SUITE PASS`、五项拓扑工具测试、`TORCH_BF16_ORACLE_PASS`、`ABI_CHECK PASS`、`BUILD PASS`。Python/Shell 语法检查通过。新增离线覆盖：混合 die、rank 与物理设备顺序不同、显式 EP32 映射、错误长度/非法值/互斥参数、跨节点合并保留各端 die 和 EID。

尚待现场执行：不同本地 die 的双卡、EP8 基础/混合 dtype、重新生成 manifest 后的 helper/L1 测试及真实 EP32。默认配置仍为全 0；现场必须显式传已验证的 `--dies`，具体命令见 README 第 5–8 节。编译或目录校验通过不算硬件数值 PASS。

## 逐 kernel 注册轮次修正

后续用户转交的现场报告：`e6b6d44` 在 CANN 9.3.0 完整编译通过；八卡空闲时仍能复现注册 rc=7。独立探针在同一个 Start/End 内第 3 个 kernel 注册失败，而每个 kernel 独立 Start/Register/End 连续 10 次成功，两个本地 die 上均有此观察。这是现场特定环境的证据，不是所有版本/所有 kernel 的注册数量上限规格。

对照旧 EP8 注册封装后，当前代码改为每个 peer 独立完成注册轮次。追加逐 peer 诊断、全部注册结束后的 kernel task args 查询及预约 XN/CKE 映射一致性检查。仍为初始化时注册一次，运行阶段串行复用共享资源。

在无卡 `cam_lyw_92` / CANN 9.2 重新完整运行 `bash build.sh`，CPU 全流程、五项拓扑工具测试、200000 样本 BF16 oracle、AIV/host 编译及 ABI 加载均通过，最终 `BUILD PASS`；`git diff --check` 通过。没有新增只检查 Start/End 源码位置的模拟测试，也没有把无卡构建记作 CCU 注册实测。

此修正尚待 CANN 9.3 有卡机器验证。README 故障定位节给出 EP4 跨过第 3 个 kernel 的复测命令、EP8 每 rank 7 个 kernel 的验收日志及 100 轮基础数值回归。EP32 的每 rank 31 个真实 kernel 仍需单独验证资源和执行；不能由 10 个探针 kernel 外推。
