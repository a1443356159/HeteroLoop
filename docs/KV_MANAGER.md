# KvManager：异步 KV 补齐的一致性与生命周期边界

新增的 [分轮恢复设计](KV_RECOVERY_DESIGN.md) 定义了 `EnsureTargets`、`QueueTargets`、checkpoint 提升、按轮传播与失效范围。版本失效、数值偏差和预测质量的区别见 [CUDA 对照报告](KV_RECOVERY_REPORT.md)。

本次改动把运行时、会话、HTP Owner、回放和 Android CLI 的权威 KV 入口统一为 `runtime/kv_manager.h`。`kv_store.h` 仅保留 `using KvStore = KvManager` 兼容入口；连续物理平面实现移到 `kv_planes.*`。这里描述的是代码与 Host 验证，不代表本次修改已重新通过 PLK110 硬件验收。

## 职责划分

| 组件 | 负责的内容 |
|---|---|
| `KvManager` | 权威 payload、轮次状态、版本与 epoch、读取合同、快照冻结、事务取消与提交、数值来源和因果闭包 |
| `ContiguousKVPlaneManager` | V1 按层/轮次连续 FP16 存储与切片读写，容量上限仍为 2048 |
| `HtpOwner` | 唯一权威写线程；设备提交、最终提交、失效和 reset 的执行顺序 |
| `AdrenoWorker` | 私有后台计算、批次边界停启、结果入队、checkpoint 批量租约和 fence 后回收 |
| `HiddenStatePool` | FP32 hidden 存储、租约代际和批量原子 in-flight 标记；保留 bridge 原始恢复输入精度 |
| `PhysicalMemoryLedger` / 平台绑定 | CPU/设备驻留与快照的物理记账、设备平面和实际传输 |
| 调度器 | 补齐时机、设备选择、QoS、债务合并及截止时间；不直接改写权威 KV |

设备私有平面与驱动对象仍由平台绑定在其所属线程创建/释放。管理器不在锁内调用驱动、等待 fence 或等待自己的 HTP 补齐。

## 对外接口

| 接口 | 合同 |
|---|---|
| `AcquireSnapshot()` / `SpanVersion()` | 返回元数据观察值；观察值本身不是可提交的计算票据 |
| `CheckRead(contract, policy, blocked_ms, hard_ms)` | 非阻塞检查 Strict/Bounded/BestAvailable 及升级条件 |
| `AcquireRead(request, contract, policy)` | 在同一把锁下检查读取合同并冻结数据；合同必须覆盖解码所读的完整前缀和轮次 |
| `ContinueToken(request, previous, contract, policy, generation)` | 校验尚未发布的当前 token 结果及原生历史，替换事务票据并冻结更深轮输入；不发布长度或 KV，最终 Commit 一次提交累计切片 |
| `Prepare(request)` | 为固定历史重放等完整起始图准备一次性事务；拒绝 resume 图 |
| `PrepareRecovery(request, boundaries)` | 验证每个 hidden checkpoint 对应的 token、轮次、KV 版本、epoch，再原子冻结补齐输入 |
| `Commit(result, generation)` | 仅由 HTP Owner 调用，整体校验并发布；失败不部分写入 |
| `Receipt(request)` | 返回该事务的首次终态与精确提交序号；后续提交不会改变它 |
| `Cancel(request)` / `CancelJob(id)` | 可跨线程调用，与最终提交在同一把锁上排序 |
| `Close()` | 关闭新事务并撤销尚未提交的票据；不提前释放设备仍在使用的数据 |
| `Materialize()` / `InvalidatePrefix()` | 仅 Owner 可调用；近似复制保留近似标签，历史变更使旧 epoch 的结果失效 |
| `Stats()` | 累积准备/提交/冲突/取消/拒绝次数、当前待提交数和关闭状态 |

`Freeze` / `CommitRecovery` 是旧嵌入接口的兼容包装。旧 `Freeze` 不能证明调用者提供的 hidden 对应哪个历史版本；新的运行时和 Android 路径均使用带边界版本的 `PrepareRecovery`。

单 token 动态执行见 [TOKEN_DYNAMIC_EXIT.md](TOKEN_DYNAMIC_EXIT.md)。未发布 token 的 continuation 不使用历史 checkpoint 的 recovery 合同：它保留输出 head/当前轮特征，旧依赖版本变化时撤销未提交结果。幂等缓存只保留回执、token 和必要特征，不保留所有历史 GraphRequest/snapshot。

## 一次补齐的时序

1. 前台解码成功提交时，保存 hidden，并记录 `position / round / prefix_epoch / version`。版本取自该事务的 `Receipt`，不能用稍后读取的全局 `published_seq()` 代替。
2. 调度器选择待补齐 span，组装 hidden 与执行参数。所有参数、batch/B8 许可和传输策略必须在准备事务之前确定。
3. `PrepareRecovery` 校验 checkpoint 来源版本，并冻结 read-set、target-set 和可选物理 payload。共享别名持有账本租约，后续历史变更不修改冻结的数据。
4. 后台在自己的设备平面上导入快照、执行计算和回读。`ExecutionBackend::Execute` 必须在正常返回及异常退出前排空已提交设备工作。真实 llama 绑定为提前失败路径增加 drain 守卫。
5. 结果进入 HTP Owner 的保留完成队列。即使此时发生取消，最终 `Commit` 仍会再次检查同一票据。
6. 全部检查通过后，写入权威 payload、更新 provenance、使保守依赖后缀失效并发布提交序号。checkpoint 租约仅在设备执行结束后回收。

```mermaid
stateDiagram-v2
    [*] --> Prepared: 原子准备与冻结
    Prepared --> Committed: Owner 校验并发布
    Prepared --> Cancelled: Cancel / Close
    Prepared --> Rejected: 冲突、旧代际、无效结果
    Committed --> [*]
    Cancelled --> [*]
    Rejected --> [*]
```

同一票据最多成功发布一次。失败后重试必须重新准备并重新计算，不能把旧结果换上新票据。重复完成返回冲突；取消先获得锁时，后来的完成返回取消；成功提交先获得锁时，取消不会撤销已发布状态。

## 提交检查与读取语义

- 票据必须属于当前管理器且处于 Prepared。
- 请求输入、范围、轮次、策略、快照元数据、read/target stamps 和物理快照所有权须与准备时一致，不能在排队后改写。
- 设备 generation、prefix epoch、实际依赖版本和目标版本必须匹配。无关追加导致全局序号变大，单独不构成冲突。
- 目标切片的坐标、唯一性与长度必须完整，生产者可见性必须成立。
- 因果闭包由权威祖先状态推导。GPU 来源沿依赖传播；后续 HTP 运算不会抹去 GPU 数值来源。
- 浅轮复制始终为 `REUSE_APPROX`，不获得原生 HTP Strict 资格。校准后的跨后端读取仍受原有显式策略与读取合同控制。

读取检查和冻结之间没有版本窗口；冻结之后的修改由提交时的版本检查处理。checkpoint 校验和冻结也在同一锁内，避免“位置仍然有效，但 hidden 属于旧 KV 版本”的错误续跑。原生追赶在 checkpoint 不匹配时重放固定已提交 token，不重新采样或再次触发工具。

## CUDA Strict 批量追赶

同步读取和置信度触发的同 token 续跑共用 `EnsureTargets`。排空或接收已提交的后台任务后，运行时按最新精确前缀从左向右处理依赖闭包。相邻行必须有相同的起始轮和目标轮，且各自的 checkpoint 仍与对应 KV 的版本、代际相符。缺失 checkpoint 的位置单独重放已提交输入。之后再次检查余下位置，防止沿用重放前的状态。

对从 H_d 续到 R_t 的区间 `[b,e)`，`PrepareRecovery` 要求 R_d 的精确前缀至少到 e，R_(d+1) 和 R_t 的精确前缀都恰好到 b。整个批次在一个事务中读取旧前缀和区间内的 H_d 边界，只写 R_(d+1) 至 R_t。返回的 KV 切片和每行 hidden 完整、版本通过校验后才发布。中间目标按行保存新 checkpoint，达到 R4 后释放。批次失败时读取仍受屏障约束。

详见[批量 Partial-Loop Prefill 的参数、数值合同和 4090 验证](CUDA_PARTIAL_PREFILL.md)。后台恢复、跨 Loop 联合合批、截断依赖和分段模型均保留各自的执行限制。

## 生命周期、背压与错误路径

事务登记表保存弱引用，默认最多 64 个活跃待提交事务。放弃的描述符不会被登记表永久保留；终态事务不占待提交额度。取消仅撤销发布许可，物理快照仍由请求、执行中的 worker、结果或独立 payload 别名持有，最后一个别名销毁后才释放账本租约。只持有事务票据不会额外保留 payload。

GPU batch 使用一组 checkpoint 租约。每个 token 的 2048 维 FP32 hidden 写入一个 8192 字节槽，默认 payload 池仍为 64 MiB。旧实现隐式转为 FP16，在 CUDA 真实运行时精度检查中发现补齐误差，现已移除该压缩；KV 平面仍为 FP16。整组租约的 in-flight 标记先校验、后统一修改；重复槽、旧代际或已提交槽不会造成部分获取。队列背压拒绝后归还有效租约；运行中取消等设备边界结束后再归还。

运行时取消/销毁先关闭管理器，再排空后台结果和 Owner 队列。CPU KV/hidden 物理对象销毁后才解除其驻留账本预留。

## 验证与当前边界

新增八组 `kv_manager_*` CTests：事务与篡改拒绝、原子读取合同、旧 checkpoint、快照/预算/租约生命周期、100 次提交取消竞争、Owner 排队后取消、GPU 运行中取消、GPU 队列背压与多租约回收。

2026-12-11 最终验证：Host 构建通过，CTest **65/65 通过**（包含新增 8 组）；llama bridge 的 10 个翻译单元与 2 个 Android 条件分支语法检查通过。后者没有执行 NDK 链接或设备代码。本次没有 SSH、ADB 或真机运行。

验证命令：

```powershell
cmake --build --preset host --parallel 6
ctest --test-dir build/host --output-on-failure --parallel 4
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

当前仍保留 CPU 权威副本和后端私有连续平面；每次事务仍冻结保守的完整依赖集合。持久化设备镜像、按版本增量传输、减少 CPU 全量副本、分页、多会话及大前缀 DMA-BUF 硬件验收属于后续工作。CUDA 和手机使用相同管理器，但参考数值来源按会话域隔离；CUDA 两条队列均在同一 GPU 执行，见 [CUDA_ACCURACY.md](CUDA_ACCURACY.md)。

后续 [PLK110 Demo 报告](KV_MANAGER_DEMO_REPORT.md) 记录了真实模型 E1、Tool-Wait、生成和工具文本 Prefill，以及发现的温控越限、修复与安全节流重跑。加入 CUDA 和精度入口后，Host 回归为 75/75。历史报告仅证明当时受测版本和路径。
