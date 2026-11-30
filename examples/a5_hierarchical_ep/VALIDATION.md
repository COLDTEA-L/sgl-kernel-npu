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
