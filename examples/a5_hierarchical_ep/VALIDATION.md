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
