# A5：C++ host scheduler、默认 direct、均衡双向 relay 与有向链路冲突

分支：`feature/a5-ccu-valuewait-callback-puncture-92-93`。
本版替代 `9d87771` 的 relay-only、双向合并资源及 Python 调度热路径。旧物理配置需重新生成。

## 当前约定与实现范围

- direct 默认存在，无需配置 EID；使用 HCCL SDK 的默认 route 0，并检查 hop=1。relay 才通过 manifest 配置。
- 不提供 relay 时只有 direct；两 rank 的 `a5_graph_gate` 接受 manifest 参数 `-`。
- 支持 direct + 0..6 relay；两边使用相同分块，双向同时收发。任务参数仍为 `4 + 2*paths`，七路径为18个。
- `mixed` 固定分配 direct 约一半，剩余在 relay 间均分；以4字节元素处理尾数，relay 间最多差一个元素，两 rank 分块完全相同。不宣称该固定比例是最优性能比例。
- 每段物理链路按方向独立编号，例如 `link:2/0/0->0/0/2` 与其反方向是两个资源。当前双向 collective 实际会预约两个方向。
- 收齐一个算子的所有 rank ARRIVED 后调度；冲突就整算子等待；全部 rank DONE 才释放。无冲突的算子可并行。
- scheduler 状态机、资源队列、消息处理、分块下发和完成聚合均在 C++。Python 只做初始化规划、进程启动/存活检查和结束后的统计，不接收 ARRIVED/DONE。
- 当前 device 穿刺仍是多个两 rank 双向通信 job，每张图有两个顺序节点。C++ 核心支持 N rank，已加入八 rank 聚合测试；另提供2/4/8 rank 的均衡路径规划。**四 rank / 八 rank device AllToAll adapter 和模型框架接入尚未实现**，不要把规划测试当作四/八 rank 上卡验证。

## 路径规划与资源结构

均衡上限 K=floor((M-N)/(N-1))。单机 M=8：N=2 时最多6条relay/通信对；N=4 时最多1条/对；N=8 时0条。
`a5_balanced_relay_plan.py` 从此上限向下搜索，所有通信对保持相同 relay 数量；一张 relay 可以服务不同、不共享链路的通信对，但不能让同一 endpoint 的多个 peer 重复占用该 endpoint→relay 链路。
检查所有方向的物理链路并集无重复、每个 endpoint 的 IO die 兼容。采用回溯避免因贪心选择顺序而错误减少 K；超过搜索预算明确失败，不伪称得到最大方案。
可显式限制 relay 候选池；不指定候选池的准备命令使用所有非通信卡。注意：**规划工具生成 relay 配置**与**算子未收到 relay 配置时仅使用 direct**是两件事。

relay 路径按 rootinfo + Atlas + hccn 实时 EID/端口验证。每一行都展开正向两跳、反向两跳。共享模式必须有同方向的 payload 链路交集，仅共享 relay 卡或 metadata 不满足要求。

direct 不由拓扑脚本选择。准备阶段只生成“可能的 SDK EID 对→有向物理资源 ID”映射；worker 在 HcclChannelAcquire 后上报实际 SDK local/remote EID。C++ 协调器核对两 rank 的正反端点一致、映射唯一，再将真正选中的 direct 双向资源加入占用集合。未知/歧义 EID 明确失败，不通过手工配置替代默认 direct。

核心结构在 `op_host/scheduler/scheduler.{h,cc}`：

- 物理资源注册成整数 ResourceId，连续数组按 ID 查占用计数。默认串行策略下计数只有0/1；uncontrolled 对照允许多个使用者并准确减计数。
- 每个资源维护 FIFO 等待节点，每个任务维护所需资源列表和 eligible 计数。
- 全部资源空闲且任务在对应队首时进入 ready queue，一次性预约后才发送 GO。等待者不部分占锁。
- DONE 聚合后释放资源，只检查各资源队首，不扫描全体 active/pending。每次查询/预约/释放的主要工作为 O(k)，k 为本任务资源数。
- ARRIVED/DONE 使用 rank 位图加计数；事件按 job/sequence/ticket 校验。完成对象可 Retire，保留每 rank nextSequence 拒绝旧事件，避免任务历史无限增长。
- 一个 C++ 事件线程拥有资源状态，无逐资源互斥锁；各 rank 通过本地 socket 连接。后续可替换为共享内存传输，核心状态机不变。
- 策略接口 `Policy(Key, occupied) -> Decision` 保留 WaitForResources、AllowOverlap、DirectOnly。当前默认 WaitForResources；AllowOverlap 仅作为 uncontrolled 对照；DirectOnly 在缺少替代 plan 时明确拒绝，尚未实现膨胀预测或自动 direct fallback。
- 零 payload channel 仍有 metadata，当前预约整个已建链 catalog。因此不能仅把已有多路径 plan 的 relay 字节置零就认为资源已缩减；后续 direct fallback 要配套验证独立 direct plan 或修改 metadata 协议。

## 调用链与 C++ 接入位置

```text
初始化：SDK default direct + 显式 relay → ChannelAcquire → 注册 PolicyKernel
        capture graph → C++ client HELLO2(实际 direct EID) → coordinator 校验 → OK

每个图内通信节点：
  ARRIVED → ValueWait → 读取policy → 各路径Write/EventWait → 对端完成握手 → DONE

普通 C++ host 线程：
  观察 ARRIVED → client.Arrive → coordinator.Arrive
  → 全rank到齐 → 查询有向资源/排队/预约 → GO(ticket, split)
  → control stream写policy，再写READY
  → 观察 DONE → client.Done → coordinator.Done
  → 全rank完成 → RELEASE → 更新相关资源队首
```

callback 只更新原子通知，不能在 callback 内阻塞等待 socket 或下发 Runtime 任务。
kernel 先等待全部非零路径，再与对端完成握手；scheduler 进一步收齐两个 rank DONE。audit/payload 验证位于资源释放之后，但任何校验失败仍使整个实验失败。
每轮尾部 drain stream 后才重置通知/gate；同一图 slot 不允许多轮并发重放。

新增 `liba5_host_path_scheduler.so` 及安装头文件 `a5_scheduler/{scheduler.h,client.h}`。`a5_host_scheduler` 仅是该库 `RunCoordinator()` 的薄封装；模型/算子库可指定唯一 coordinator，用 C++ 线程运行入口，各 rank 用 client 连接，也可直接使用 Scheduler 类。不会为每个 rank 建立一份互不协调的资源表。
本次不自动改写 SGLang/模型 forward；跨 rank 共享 coordinator 生命周期仍需应用初始化一次，图内通知与 gate 由算子 host 实现封装。

## 1. 构建与 CPU 检查

```bash
unset LD_PRELOAD
source /usr/local/Ascend/cann-9.3.0/set_env.sh
bash scripts/build_a5_ccu_urma_route_probe.sh \
  --cann-path /usr/local/Ascend/cann-9.3.0 --build-dir /tmp/a5-scheduler-build
/tmp/a5-scheduler-build/a5_graph_gate --check-abi
A5_SCHEDULER_CPU_CLIENT=/tmp/a5-scheduler-build/a5_gate_scheduler_client_cpu \
  python3 -m unittest discover -s tests/python/deepep -p 'test_a5_path_scheduler_cpu.py' -v
python3 -m unittest discover -s tests/python/deepep -p 'test_a5_relay_graph_gate_cpu.py' -v
```

构建脚本的 ctest 包含原 public_ccu_host 和新 path_scheduler C++ 核心测试。
CPU fixture 只模拟通知和worker标记，不能用于上卡/性能结论。
9.2 开发容器无 NPU；编译/ABI/CPU 测试不替代 9.3 的七 channel 注册、capture/replay 或真实链路验证。

本次已在 `cam_lyw_92` / CANN 9.2.0 完成编译、动态库加载及上述 gate API/ABI 检查；2 项 C++ 测试、12 项 scheduler 拓扑/协议测试和4项 gate launcher 测试通过。后续在目标 CANN 版本完成第1步构建后，执行第2步准备、第3、4步正确性检查，最后执行第5步性能对照。

## 2. 准备默认 direct + 最大均衡 relay 的冲突计划

```bash
python3 scripts/prepare_a5_physical_conflict.py \
  --root-info /etc/hccl_rootinfo.json \
  --topology-json /usr/local/Ascend/driver/topo/950/atlas_950_1.json \
  --managed-devices 0,1,2,3,4,5,6,7 --scenario shared \
  --a-devices 2,3 --b-devices 0,1 \
  --a-relays auto --b-relays auto \
  --output-dir /tmp/a5-cpp-shared
```

所有卡号可改。auto 会尝试每组全部六张外部 relay，实际数量由拓扑、端口绑定、IO die 兼容性确定，不保证本机一定支持6条。
需要先缩小测试时，可使用 `--a-relays 0,1 --b-relays 2,3`。
检查 `selection.json` 中每组实际 relay 数量、双向 paths 和 `shared_payload_links`。找不到同方向物理冲突时失败，不退化成共享卡实验。

四卡均衡规划检查（不启动 device 算子）：

```bash
python3 scripts/prepare_a5_balanced_alltoall.py \
  --root-info /etc/hccl_rootinfo.json \
  --topology-json /usr/local/Ascend/driver/topo/950/atlas_950_1.json \
  --managed-devices 0,1,2,3,4,5,6,7 --devices 0,1,2,3 \
  --output-dir /tmp/a5-four-rank-plan
```

验证六对通信的 relay 数一致、正反方向都在计划中、无内部有向链路冲突。拓扑完备时每对1条，否则统一减少，禁止给部分对额外加第二条。

## 3. 上卡正确性：冲突等待、全rank DONE 才释放

```bash
python3 scripts/run_a5_serial_scheduler.py \
  --binary /tmp/a5-scheduler-build/a5_graph_gate \
  --config /tmp/a5-cpp-shared/config.json \
  --schedule serialize --mode GRAPH --notify CALLBACK \
  --bytes 4194304 --iters 4 --warmup-iters 0 \
  --cohort-barrier --grant-delay-ms 200 --require-blocked \
  --timeout 300 --output-root /tmp/a5-cpp-correctness
```

默认使用 worker 同目录的 `a5_host_scheduler`，也可显式 `--scheduler-binary`。
四个 worker 每个8个 GATE_OP_PASS；所有 audit/payload 正确且零退出，C++ coordinator 输出 CPP_SCHEDULER_PASS，launcher 输出 SERIAL_SCHEDULER_ALL_WORKERS_PASS。
events.jsonl 的 SDK_DIRECT 记录实际 direct 资源ID；GRANT/RELEASE 的资源ID通过 physical_plan.json 映射回方向和端口。必须验证同资源 GRANT 不重叠，且 RELEASE 前两个 rank DONE 均到齐。
依次跑 EAGER/GRAPH × CALLBACK/D2H。200ms 仅用于观察等待，不用于性能结论。

## 4. 无冲突及 direct-only 对照

无冲突配置必须限制 relay 池，否则 auto 最大化后可能故意产生跨job链路交集：

```bash
python3 scripts/prepare_a5_physical_conflict.py \
  --root-info /etc/hccl_rootinfo.json \
  --topology-json /usr/local/Ascend/driver/topo/950/atlas_950_1.json \
  --managed-devices 0,1,2,3,4,5,6,7 --scenario disjoint \
  --a-devices 2,3 --a-relays 0,1 --b-devices 4,5 --b-relays 6,7 \
  --output-dir /tmp/a5-cpp-disjoint
```

用第3步命令更换config，去掉require-blocked；预期首个 RELEASE 前已有多个 GRANT。C++ 在拿到实际 SDK direct 后还会再次检查无冲突条件。
direct-only 可将上述两个 relay 参数都改成 `none`，或者在config的jobs中省略 relay_phys/relay_manifest。默认 direct 不需要额外配置。
独立 gate launcher 也支持省略relay参数：

```bash
python3 scripts/run_a5_relay_graph_gate.py \
  --binary /tmp/a5-scheduler-build/a5_graph_gate --devices 2,3 \
  --mode GRAPH --notify CALLBACK --policy direct --hold-ms 0 \
  --iters 4 --output-root /tmp/a5-direct-gate
```

## 5. 性能对照与物理证据

```bash
for schedule in uncontrolled serialize; do
  python3 scripts/run_a5_serial_scheduler.py \
    --binary /tmp/a5-scheduler-build/a5_graph_gate \
    --config /tmp/a5-cpp-shared/config.json --schedule "$schedule" \
    --mode GRAPH --notify CALLBACK --bytes 67108864 --iters 50 --warmup-iters 5 \
    --cohort-barrier --grant-delay-ms 0 --poll-us 50 --timeout 600 \
    --output-root /tmp/a5-cpp-perf
done
```

两组使用完全相同 direct+relay catalog、双向分块、通知与C++控制链，只改变是否允许资源重叠。
再分别加 `--only-job a` / `--only-job b` 测独立耗时和HCCN；catalog不变。测试4/16/64/256MiB，各重复至少三次，交替顺序并记录背景负载。
共同有向 relay 链路两端要有物理流量证据；uncontrolled 要确认实际数据搬运重叠，GO/预约重叠本身不足以证明数据重叠。
对照单独A/B的同一方向端口计数，确认不是只有共享relay卡，也不是仅反方向端口同时活跃。

输出：physical_plan.json、SDK_DIRECT事件、拓扑/provenance/manifest快照、coordinator.log、events.jsonl、metrics.jsonl/json、summary.json和worker日志。
统计 host monotonic 时钟下的到达差、cohort等待、资源等待、预约时长、ready→done和workload iteration span。Python只在结束后汇总。
这些时间包含socket、Runtime提交、polling和节点间验证；不代表纯device时间或真实模型吞吐。性能没有改善也如实报告。

## 失败边界

区分拓扑准备、SDK direct映射、HCCL初始化/jetty、channel建立、CCU注册、图捕获、调度协议、完成等待及payload校验。
同一卡可作为自身job端点和其他job的relay，需要目标机验证；七路径注册也需上卡。未知SDK EID不能通过伪造资源名绕过。
超时/worker退出只终止实验，绝不按超时释放资源并继续伪造成功。缺少某个rank DONE始终保持预约。
