# AIV planner → mapped XN → CKE → CCU 最小验证

## 当前状态

**已编译、链接并完成无卡 ABI 检查；尚未在 NPU 上运行。不能据此宣称方案可行。**

2026-11-30 在 `8.146.225.22` 的 `cam_lyw_92` 容器中检查通过：

- 架构：aarch64；CANN：`/usr/local/Ascend/cann-9.2.0`。
- AIV 编译器：bisheng/clang 15.0.5，`2026-10-15T17:21:21+08:00`，
  `clang-5c68a1cb1231`；目标 `dav-c310-vec`。
- `planner.cpp` 生成真实 AIV 设备代码及 Host launch stub；`main.cc` 使用公开 CCU API。
- Host 使用 `-Wall -Wextra -Werror` 编译。
- 所需 Event/XN 分配与地址查询、CCU 注册/下发符号均解析到上述 CANN 的 `libhcomm.so`。
- 没有调用 `aclInit` 或执行 NPU 测试；没有测试性能、图重放或真实 relay。

## 要回答的问题

在 **Host 已准备资源、提前提交 CCU 程序** 的前提下，能否由 AIV：

1. 读取 8×8 合成流量摘要，计算 helper 与 direct/relay 分片大小；
2. 向公开资源 API 映射出的 CCU Variable（XN）地址写入本轮计划；
3. 写 CKE gate 触发 CCU，让 CCU 根据这个计划执行不同分支；
4. 在 device 上观察 CCU 完成 epoch，完成重复执行。

```text
Host 初始化
  ├─ 创建 CCU instance、thread、独立 AIV stream
  ├─ HcommCcuVariableAlloc/GetAddr：7 个 XN 控制字段
  ├─ HcommCcuEventAlloc/GetAddr：1 个 CKE gate
  └─ 注册一次 CCU kernel，taskArgs 数量必须为 0

每轮
  Host：更新测试输入、预提交同一个 CCU kernel（不提交 helper/分片参数）
                  │                         │
                  ▼                         ▼
  AIV：读取流量表 → 选路径/分片       CCU：ready=1 → EventWait(gate)
         │                                       │
         ├─ 写映射 XN + 屏障                      │
         └─ 写 CKE gate ──────────────────────────┘
                                                 ▼
                                      按 XN 中路径选择分支/拷贝
                                                 │
                                      完成拷贝后写 done=epoch
                                                 │
  后续 AIV：有界等待 done=本轮 epoch ◀──────────────┘
  Host：最后同步、下载结果，与独立 oracle 比较
```

Host 每轮仍有普通的预提交动作。这里要验证的是 **AIV 产生计划之后不需要 CPU 读取计划、再提交/唤醒 CCU**，不是 Host 永远不参与下发。CPU oracle 只用于测试结果比对，不传入 kernel。

本 demo 使用 **单卡本地拷贝** 作为可观测的数据动作：不同逻辑路径对应不同源数据模式，分片边界改变会改变输出。因此既检查“信号通了”，也检查“CCU 真按 AIV 的选择执行了”。

**逻辑 helper 编号不代表真实物理 relay。** 本 demo 不创建网络 channel，不获取 EID，不传输跨卡 payload；通过后仍需验证真实 direct/relay 通道、多卡流量汇总和 IO die 透明转发。不能用它证明 relay 不落 HBM，也不能用它证明普通 HBM CommandBlock 可读写。它专门隔离 planner→CCU 控制链路。

## 设计来源与前提

- `HcommCcuVariableAlloc/GetAddr`、`HcommCcuEventAlloc/GetAddr` 来自目标容器实际安装的
  `include/hcomm/ccu/ccu_res.h`，不猜测 CKE ID、不把 Event handle 当作物理编号。
- `ccu::Variable(acquiredHandle, index)` 与 `ccu::Event(acquiredHandle)` 将预留资源引入 kernel。
- AIV CKE 写法参考 [PTO ccu_trigger.hpp](https://github.com/hw-native-sys/pto-isa/blob/d5008d76c67d180e2a8a184001576b68d81d6c3e/include/pto/comm/async_common/ccu_trigger.hpp)：
  `mask | (1ULL << 63)`，配合 `dcci`、`dsb`、流水线屏障。
- 编译使用 CANN 自带 PTO 头文件；不依赖 PTO 的旧版 `CcuKernel/CcuRep` Host C++ ABI、额外源码仓库、MPI、PyTorch 或 gtest。
- XN 映射地址是否能由当前 AIV 稳定访问，以及其排序/回读行为，**就是本次需要上机验证的内容**。
- 数据拷贝通过带 token 的 `LocalAddr`，每个 token 仅覆盖其自身单次分配的内存。
  没有把普通 HBM 指针直接送给标量 `Load/Store`。

## 上机准备与编译

需要 A5/Ascend 950、匹配驱动的 CANN 9.2 或包含相同 API 的版本，以及一张允许测试的空闲卡。
只需单进程单卡，无 rank table，无网络 EID，无 root 权限需求。

```bash
cd /home/liuyuanwen/sgl-kernel-npu
git fetch origin
git switch experiment/aiv-planner-cke-trigger

source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
unset LD_PRELOAD

bash examples/a5_aiv_planner_cke_demo/build.sh
```

`build.sh` 不安装/覆盖系统 HCCL，不改 Python wheel。产物仅在本目录 `build/`。
请在目标机重新编译，避免混用容器与目标机不同版本的头文件或动态库。

成功结束必须出现：

```text
ABI_CHECK PASS (no NPU execution)
BUILD PASS: .../build/aiv_cke_demo (hardware execution not performed)
```

这两行只代表构建与动态符号检查，不代表测试通过。

## 推荐运行顺序

先查可用逻辑卡号，再替换下方的 `0`。若设置了设备可见性变量，`--device` 使用进程看到的逻辑卡号。
`--die` 是 IO die 编号，不是卡号；默认 0。只在确认目标 IO die 启用且空闲时尝试 1。

先运行最短的 gate 检查：

```bash
timeout --kill-after=5s 60s \
  examples/a5_aiv_planner_cke_demo/build/aiv_cke_demo \
  --device 0 --die 0 --mode gate --iterations 1 --hold-gate
```

再执行完整三阶段，每个阶段是独立进程，各重复 24 次：

```bash
bash examples/a5_aiv_planner_cke_demo/run.sh 0 0
```

脚本任一阶段失败就停止，保留日志。默认目录是 `examples/a5_aiv_planner_cke_demo/logs/<时间_PID>/`；
可用 `LOG_DIR=/path/to/logs` 指定。

| 模式 | CCU 实际执行 | 通过代表什么 |
|---|---|---|
| `gate` | gate 等待 → 写完成 epoch | AIV 写 XN、CKE 触发、CCU→AIV 回读链路成立 |
| `plan` | gate 等待 → 按 path 走分支 → 写分支结果/epoch | AIV 计划被 CCU 正确消费 |
| `copy` | gate 等待 → 按 path、directBytes、relayBytes 拷贝 → 写 epoch | 计划实际影响数据动作，分片与完成顺序正确 |

输入覆盖 direct 胜出、helper 0/3/4、helper 平局、direct/helper 平局、1/4 与 1/2 分片、512/4096 字节和零字节。
helper 候选为本节点 8 个逻辑 rank，排除 source=1、destination=2；对应讨论中的 9→10。
输入是合成流量计数，不是实时硬件端口计数。

`--hold-gate` 只在第一轮做负向对照：AIV 写好计划但不写 CKE；随后确认 CCU 已写 `ready=1`，
但 `done` 未变化，copy 模式下输出也未变化，最后由单独的 AIV kernel 释放 gate。
其余轮次 planner 与触发在同一 AIV kernel 中连续完成，无中间 Host 握手。

## 通过判据

每个模式需要同时出现：

```text
GATE_HELD PASS (CCU ready, no completion/data before AIV trigger)
ITER_PASS ...                 # 24 行，epoch 单调递增
RESULT PASS mode=... iterations=24 device=... die=...
```

最后脚本输出 `SUITE PASS logs=...`。测试检查：

- AIV 的 helper/分片结果与 Host oracle 一致，CCU 分支记录一致。
- AIV 观察到的 done 是本轮 epoch，旧完成信号不能让下一轮误通过。
- copy 模式逐 word 比对 direct 和 helper 两段，未使用尾部必须保持 sentinel。
- 各轮源数据变化，避免重复使用旧数据却通过。
- 不释放 gate 时不完成；释放后完成。

只有三阶段全过，才记录 **“单卡 AIV planner→XN→CKE→CCU 控制链路验证通过”**。
随后才进入实际 direct/relay channel 的小规模扩展；本分支不编写完整 dispatch/combine 算子。

## 失败定位

所有 API 错误带调用名和原始返回码，日志包含最后一个 `PHASE` 和 `ITER_BEGIN`。

| 停止位置 | 首先排查 |
|---|---|
| ABI_CHECK 前 | 版本不匹配或误载库；查看打印的 library 路径与 `LD_LIBRARY_PATH` |
| `instance_create` / `reserve_xn_cke` | IO die 是否启用、资源配额、API/驱动支持；尚未到 AIV 触发 |
| `thread_create` | standalone CCU thread/stream 支持情况 |
| `payload_allocate_and_token` | module 3 HBM 分配/token；先运行 gate/plan 隔离数据内存问题 |
| `register` / `register_end` | 预留 XN/Event 引用、CCU 指令生成与资源验证；不是运行时 cache 问题 |
| `aiv_xn_init` | AIV 对映射 XN VA 的访问能力 |
| `negative_control_gate_held` | CCU 未到 ready、提前完成或映射读写问题；未到 ready 记 FAIL，不能算 gate 有效 |
| `ITER_BEGIN` 后超时 | AIV 触发可见性、EventWait、done 回读；结合 gate/plan/copy 的分界定位 |
| `CCU took wrong branch` | XN 计划读取/排序或分支语义 |
| `payload mismatch` | 分片、copy 地址/token、数据完成顺序 |

设备 observer 有 `--max-polls` 上限（默认 1000000），stream 同步有 `--timeout-ms` 上限（默认 10000ms），
外层另有进程超时。observer 超时可用较大 `--max-polls` 重测，但不能把增加上限当作修复。
失败进程打印 `RESULT FAIL` 后退出，不在可能仍等待 gate 的任务上做无限期清理；不要在同一进程复用失败资源。
退出码 124/137 或只有部分日志都视为失败/超时，不能算 PASS。

请保留三阶段完整日志、构建日志、CANN/驱动版本、卡号/IO die，以及 NPU runtime 错误日志。
无需打印或分享内存 token。

## 编译容器复现

`cam_lyw_92` 的 `/workspace` 挂载的是另一份已有工作区，因此本实验复制到容器 `/tmp`，未改动该挂载区：

```bash
docker cp examples/a5_aiv_planner_cke_demo cam_lyw_92:/tmp/a5_aiv_planner_cke_demo
docker exec cam_lyw_92 bash -lc \
  'source /usr/local/Ascend/cann-9.2.0/set_env.sh && bash /tmp/a5_aiv_planner_cke_demo/build.sh'
```

构建与无卡 ABI 检查不会自动运行硬件测试。`run.sh` 才会执行硬件测试。
