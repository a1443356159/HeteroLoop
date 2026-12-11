# V1.0 设计与当前实现差距审计

后续实现说明见 [TOKEN_DYNAMIC_EXIT.md](TOKEN_DYNAMIC_EXIT.md)：开始补齐 A01 的单 token 续跑、A04 的后台失效重建，并精简 A05 的幂等缓存。下文是 `adc7122` 的原始审计与当时复现，不回写为新版测试结果。

审计代码：`adc7122a175059ec9f9afc2a64b2b9f3aa1ea3fe`。输入：用户提供的《HeteroLoop：完整论文框架与系统设计方案（V1.0）》，1346 行，SHA256 `319f09db606f14fadbaf3d6ad07a3af892feddbc50aaa94f73ba7a6ac5f3b2f5`。

本轮读取设计、源码及既有实测证据，并执行一个 Windows Host mock 复现。没有连接手机/远端 GPU，没有修改运行时代码，也没有重新开展模型质量评测。设计引用的其他实验/项目 Batch 1 数字不当作当前仓库的新实测结果；报告中的建议接口均为待实现方案。

**结论：执行与 KV 一致性骨架已建立，但论文主线尚未闭环。尤其 Method 1 目前是“预先选定深度后执行”的控制框架，尚未实现基于当前 token 各轮置信度、可原地续跑的动态早退。固定 R2 的 demo 是诊断基线，不能作为该方法完成的证据。**

## 1. 应当如何理解设计中的动态 loop

设计 §6.1–6.3 区分三个粒度：

| 粒度 | 应有含义 | 不应混淆为 |
|---|---|---|
| Decision chunk，8/16/32 | 根据已观察到的历史、阶段、风险与资源，为下一窗口选择默认输出深度 | 整个请求固定 R2，或一次提交 16 个自回归 token |
| Token guard | 检查本次 token 的当前 loop 状态；不安全则在提交输出前继续执行后续 loop | 用上一个 token 的低熵保证当前 token 也安全 |
| Recovery span / dispatch batch | 按依赖把历史欠缺计算组织成连续段，再拆成 B1/B2/B4 提交 | 把 chunk size 直接当成 GPU batch size |

chunk 默认深度可以是 R2，但窗口内遇到困难 token 后实际执行深度应能变成 R3/R4，并通过迟滞保持保守状态。`chunk_size=1` 只表示每 token 重选计划，不自动意味着已经实现同 token 内的继续计算。

设计还要求输出质量和 KV 质量分开：修复历史 KV 不能撤销已经输出的错误 token。固定历史下恢复后 logits 相同，也不能推出浅轮自由生成质量相同。

## 2. 当前真实路径为什么仍不满足 Method 1

### A01 — 当前 token 内的“观察—决定—续跑”缺失（P0，代码确认）

- `src/runtime/engine.cpp:84` 读取最近已提交步骤的 `LatestFeatures()`，第 86 行在执行前决定本次深度；第 94 行在执行完成后更新特征。
- `src/runtime/session.cpp:10` 把选定的 depth 写入 `r_end`，一次调用 backend，然后 argmax、Commit、缓存 StepOutput。没有待决 token 的连续计算状态。
- `patches/bridge/llama-heteroloop.cpp:237` 要求 resume 图同时跳过 embedding 与 LM head，并禁止导出特征。当前 resume 是 KV recovery 用途，不能直接当成“本 token 续跑后再作输出决策”的接口。
- 第 279 行的 loop 循环全部包含在预先确定的图中；CPU 无法在图内 R1/R2 结束时介入决策。

**影响：**突然出现的困难 token 无法根据本次候选输出的风险提高深度；之前步骤的特征可用于因果合法的 chunk 计划，但不能替代当前 token 的 guard。

### A02 — 有真实 entropy/margin，尚无可用的质量准入合同（P0，代码和模型日志确认）

- bridge 当前主要导出 R1 的特征：`r1_hidden`、R1 logits、可选 `cls.weight/cls.bias` 单次 sigmoid，以及 R1/L0 attention probe。没有每轮累计退出概率，也没有 `Δh` 特征。
- `src/backends/llama_cpp/device_backend.cpp:44` 要求 entropy、margin、gate、far-attention 全部有限才把 `Features.valid` 设为 true；第 46 行始终把真实模型的 `calibrated_low_risk` 设为 false。
- `src/scheduler/router.cpp:31` 在默认阶段先验开启时，未标定特征直接保护到 R4。
- 已有 4090 adaptive 实测导出了 14 条真实 entropy/margin 记录，但 gate 为 null、calibrated 为 false，实际输出深度只有 R4。不能把 Host 人工标记的低风险输入当成真实模型标定。

**改进：**先核对源模型、GGUF 导出及 gate tensor 命名，明确原始门控能否完整接入；或建立经过 held-out 校准的替代 guard。使用逐字段 availability、逐轮来源及模型/后端/数据集指纹，区分“测得特征”和“可获准浅退”。不能把缺失 gate 填成高概率、直接置 valid=true，也不能靠关闭 guard 宣称动态早退完成。

### A03 — 风险和未来系统成本仍大量依赖默认输入（P1，代码确认）

- `RouterInput` 的 `exit_risk={1,0.4,0.1,0}`、decode 时延数组、overlap=0、future_demand_probability=1 为默认数值；当前真实 CLI 没有把它们完整替换为每深度的校准预测与当前设备的实测成本。
- `Generate` 将 future_demand_probability 直接设置为 0，也不是在线需求预测器。
- `Cost(d)` 已计入未来补齐代价与 pending debt，但没有把真实 per-depth 风险、碎片化/闭包放大、共享带宽与质量预算组成完整可行域。当前置信度更多承担二值准入，尚不是完整的深度风险估计器。
- CUDA profile 明确标记为未实测的归一化成本；它不能证明 CUDA 的联合调度最优。

**改进：**先筛除超过质量预算的深度，再在可行深度内比较当前 decode、未来因果闭包补齐、同步和前台干扰代价。chunk 风险只从已观察数据预测；当前 token 风险由本 token 的实际 loop 状态更新。

### 固定深度为何仍存在

`FeatureFlags::Ablation` 明确关闭 adaptive；`CliConfig::Effective` 的 ablation 默认 B0=R4、其他 arm=R2；`Coordinator::PlanStep` 优先处理 fixed_output_depth。`configs/cuda_accuracy_r2_async.json` 也明确关闭 adaptive/guard，固定 R2。

这些是合法的基线与调度链路诊断，用于隔离 2×2 需求/资源机制。`configs/v1_full.json` 则配置 adaptive=true、fixed_output_depth=0，但当前模型输入不足以获准浅退。不能把固定 R2 套件的通过计为真实动态路由通过。

## 3. 新发现：真正变深度后，后台恢复还存在缺口

### A04 — 混合深度失效 checkpoint 未在后台路径自动重建（P0，Host 可复现）

复现使用真实运行时、KvManager、owner/worker 与两个 CUDA-domain mock backend。输入人工指定为低风险，只为触发控制路径，不是模型精度证据。

1. token 0 选择 R1，token 1 选择 R2，后者读取物化的最近轮 KV。
2. 进入 Tool-Wait，后台先把 token 0 补到 R4。
3. KvManager 正确失效 token 1 受旧依赖影响的 R2 状态，其 checkpoint 不再可用于精确恢复。
4. GPU 后台路径仍走 `RecoveryRequest → PrepareRecovery`；校验失败后只释放临时租约并 return，下次仍尝试旧 checkpoint。
5. Strict 读取时，primary 路径的 `RepairRequest` 能选择固定 token 重放，最终恢复成功。

实测输出：

```text
output_depths=1,2
after_background_strict_prefix=1 pending_rounds=2 token1_round2_valid=0
secondary_executions=1
after_strict_action=0 strict_prefix=2
```

后台经过 100 次 Tick、约 200 ms 等待后仍未推进第二个 token；随后 Strict action=Pass，将前缀补到 2。它没有非法放行旧 KV，但异步机制退化为同步追赶。源码位置：`engine.cpp:123` 的 primary replay fallback，与第 259–266 行只有 resume/异常返回的 secondary 路径。

**改进：**显式产生 `CheckpointInvalid` 状态，重新评估依赖闭包；支持在获准设备重放固定输入并重建 checkpoint，或有意切换 primary 恢复。对缺失、驱逐、旧版本 checkpoint 提供相同有界 fallback，记录原因和额外 loop 数，避免静默重复尝试。加入 R1/R2/R3 混合深度、阶段升深、后台取消和工具提前返回的测试。

此复现不改变手机 GPU Strict 禁令，也不证明真实 CUDA/HTP 对该混合深度轨迹的数值等价。现有硬件精度证据只覆盖短前缀、观察到的 B=1 等受测形状。

### A05 — Session 保留完整历史请求元数据，内存账本仍不完整（P1，代码确认与 ABI 尺寸诊断）

`InferenceSession::committed_` 保留每个已提交 token 的 StepOutput。设备路径清掉了 payload 别名、slices 和 logits，但保留 `request.snapshot`、read_set、hidden 等。snapshot 的 slots 数量等于配置 capacity，而不是仅当前有效 token 数。

当前 Windows ABI 测得 `sizeof(Slot)=40`。若 capacity=2048，缓存 2048 步，仅重复 slots 元素净载荷便是：

```text
2048 steps × 2048 capacity × 4 rounds × 40 B = 671,088,640 B = 640 MiB
```

这不是实际运行到 2048 token 的 RSS 测量，未包含 read_set、map/vector、hidden、临时副本等；也不直接断言 Android ABI 相同。但代码保留全量请求及其未按缓存增长单独计账的问题已经成立。它还与“只为有债务的位置保留 hidden”目标不一致。

**改进：**幂等缓存只保存 StepKey、token ID、commit receipt 和必要终态；恢复 hidden 由有界 checkpoint 池持有。需要重返 logits 的接口应定义显式、受预算约束的留存合同。为 metadata、诊断留存和驱动 envelope 分开记账，再做长前缀压力验证。

## 4. 其他机制与设计的差距

| 机制 | 已有实现/证据 | 尚缺内容及改进 |
|---|---|---|
| KV 一致性 | 单 owner、不可变 snapshot、一次性事务、版本/epoch、来源传播、原子 Commit、取消/fence、原生/近似严格区分 | 保留这些合同；为同 token 多阶段计算增加专门事务状态，不能让 recovery 图冒充 decode 续跑 |
| 目标深度 r_i | d 与 KV 目标解耦；多数路径目标为 4，特定 Final Response 条件下可等于 d | 缺少完整的在线目标重估/retarget API；不能任意对旧 job 从 R4 改为 R2/R3、撤销并重建闭包计划 |
| KV debt | 连续 span、Dormant/ready/dispatched/completed、deadline/priority、Strict 追赶 | expected_gain 默认 1；登记时 deadline 固定 now+1000；完整需求预测、价值估计与真实使用期限尚未闭环 |
| Tool-Wait | 真实窗口内执行后台计算，工具返回后过屏障；已有手机历史与 CUDA 证据 | CLI 的 400 ms 等待没有完整进入调度成本：AdmissionContext.remaining_window_ms 当前未由 runtime 设置，默认 0；预测窗口/提前返回与调度计划须接通 |
| Checkpoint 生命周期 | 版本化 FP32、租约代际、批量 in-flight、fence 后回收 | 缺少按价值驱逐、Dormant 保留策略及自动重建；混合深度失效案例需要优先修复 |
| QoS | GREEN/YELLOW/RED/URGENT、迟滞、GPU 批次边界停启、数值温控硬准入 | 真实滑动/WebGL 生产端及干净 inflation 基线未接成完整部署；当前 probe_known=false 主要保守 YELLOW；尚无完整 P99/jank SLO 闭环 |
| 紧迫度 | deadline 影响队列排序 | 设计的 URGENT 是债务到期；代码 QoS::URGENT 是温度/内存危险。应拆成 ResourcePressure 与 JobUrgency 两个维度，到期任务不得突破热/内存硬停止 |
| 硬件亲和性 | recovery 能选 primary/secondary；有 affinity 配置 | 手机主 decode 仍固定 Hexagon，Adreno 为 secondary；`bidirectional` 不等于已测四种主设备分工。CUDA 两队列同 GPU不能代替手机 Mode A–D 的 profile |
| 离线 profile | HTP/GPU 时间、batch/context bucket、staging 输入 | 尚缺完整 per-depth、特征开销、并发竞争、P99/前台干扰、迁移和能耗表；router 与平台 profile 的接线仍不完整 |
| 数据面 | 连续 FP16 平面、CPU 权威副本、私有镜像、DMA 导入代码与手机 4 KiB 自检 | 每步仍复制保守的完整因果前缀并逐片导入/回读，缺持久设备镜像和按版本增量同步；大前缀 DMA 实图/收益尚未验收 |
| 权重/驱动内存 | Scheme A 双布局独立加载；实际句柄对账及保守 driver envelope | Scheme B/C 未实现；weight_audit 是基于已知接口能力的只读诊断，不能当成完成了物理共享或精确驱动私有驻留测量 |
| Agent 与评测 | 真实贪心生成、输入工具文本 Prefill、阶段事件、teacher-forced 精度入口 | 工具结果由文件提供，尚无自主工具执行与完整多任务 Agent benchmark；缺原始 Native Gate baseline、动态早退任务质量、同质量/QoS 对照 |

## 5. 实现过程已经推翻或收紧的设计假设

1. **FP16 KV 不等于 FP16 hidden checkpoint 可无损恢复。** 4090 实测曾发现旧 hidden 池压缩造成后续 R4 logits max-abs 0.206894。已经改为 FP32（8 KiB/token，2048 位置 16 MiB，payload 池仍 64 MiB），同一小样本恢复误差归零。手机新版仅交叉编译通过，尚未重跑。
2. **独立 E1 与真实 Runtime 恢复不是同一条完整路径。** 旧 E1 直接传 FP32 hidden，未覆盖池压缩；此次混合深度复现又显示失效重建分支不同。验收必须覆盖实际 checkpoint、调度、取消和发布。
3. **HAL Status=0 不能单独证明 NSP 温度安全。** 历史手机越限已促成真实传感器及不可关闭准入修复；后续需求紧迫度设计不能撤销这些限制。断连原因仍未证实。
4. **同一后端来源与全体图形状数值等价是不同证据。** CUDA 本域 reference 并非 Hexagon 等价；B=1/短前缀的逐位结果不能外推到 B2/B4、长上下文或跨后端。
5. **DMA 导入成功不等于没有复制，也不等于共享权重。** 当前手机导入镜像后仍复制进 GPU 私有平面；CPU/设备多份 KV 与保守快照是主要流量来源。
6. **图计算速率不等于系统端到端速率。** 既有 CUDA B0 为约 159 graph tok/s、42.7–42.9 end-to-end tok/s；须分析 snapshot/import/readback/资源采集，而不能只用减少 loop FLOPs 推导系统收益。

## 6. 推荐的统一动态 token 接口与执行流程

建议新增一个平台无关的 TokenExecution/ExitController，继续使用现有 KvManager 与提交 owner，不再另写 CUDA 专用早退逻辑。

```text
BeginToken(input_token, history_version)
  → chunk planner 给出默认深度和风险预算
  → RunRounds(0, default_depth)             # 可用缓存的融合图
  → InspectCurrentRound(gate, margin, entropy, Δh, protected_slot)
      安全：FinalizeToken / sample exactly once
      不安全：EnsureReadable(next_round) → RunRounds(d, d_next) → 再检查
  → 原子发布最终输出与已完成 KV，登记尚有价值的 debt
```

该流程需要补齐以下合同：

- **图用途分离：**token continuation 允许 resume 后导出当前轮特征和 LM head；KV recovery 仍可跳过 head。不能简单把现有 `recovery=true` 改个名称。
- **计算与输出提交分离：**内部 R1/R2/R3 不得触发重复采样、工具调用或 StepKey 幂等终态；只有确定退出时发布一次输出。
- **版本跨 round 一致：**升深前的 KV 补齐若改变了 earlier round 所依赖的历史，旧 hidden 必须重算或继续读取同一有效版本视图，不能无条件原地续跑。事务冲突要有有界重启策略。
- **按需采集特征：**gate/Δh 优先，昂贵的完整 logits/far-attention 采样需计入成本；不要求每 token 都提交四个独立图。可先实现融合的 0→chunk 默认深度，再按风险继续执行剩余段。
- **风险预算与缺失特征：**没有经验证的 guard 时保持 R4；分开标记未观测、观测有效和已校准，按模型/精度/后端加载校准合同。
- **平台差异仅为能力：**手机与 CUDA 使用同一 ExitController 与事务逻辑，backend、profile、温控资源、数值来源分别适配。两平台实际深度分布可能不同，但不应采用两套相反语义。

## 7. 实施与验收顺序

| 优先级 | 交付 | 通过条件 |
|---|---|---|
| P0 | 同 token continuation、只提交一次输出、真实特征与校准加载 | 未设 fixed depth 的真实模型执行中，当前 token 的风险能在提交前触发升深；日志说明退出原因，缺失/未知保持保守 |
| P0 | 混合深度 checkpoint 失效/重放与有界 fallback | R1/R2/R3 混合前缀不因旧 checkpoint 静默停止后台推进；Strict 仍无非法放行，取消后无重复输出 |
| P1 | 深度 oracle/guard 训练与 held-out 自由生成 | 相同输入历史下导出各深度分布与来源；局部 KL/Top1 只是代理，另以任务准确率/截断率/工具成功率验收 |
| P1 | 有界 StepReceipt 缓存与完整 CPU/VRAM 预算 | 不再为所有历史 token 保留完整请求/snapshot；长上下文实测 RSS/PSS、预算与留存一致 |
| P1 | 需求、deadline/window、profile 和 urgency 接线 | r_i 能重估，窗口剩余时间实际进入成本；资源压力与债务到期可同时表达，硬安全限制优先 |
| P1 | 真实手机 QoS、必要硬件分工和增量数据面 | 先验证必要分工与 B1/B2/B4；匹配质量、QoS、温度和内存测量真实 Agent 延迟与流量 |

固定 R1–R4、固定轨迹 2×2 矩阵仍应保留作诊断。Method 1 的 Token/Chunk 1/8/16/32 对照则必须启用真实动态早退，并报告平均/p95 loop 数、逐深度分布、窗口内升深率、特征开销、额外重放 loop、净补齐工作与任务质量；不能仅比较 fixed R2 下的 chunk 参数。

8K 按需分页、物理权重共享、多会话/ragged、Dory 泛化可作为明确标注的后续项；不应为了补齐所有扩展而推迟核心动态早退与依赖正确性。新版手机未验证的事实与已有历史报告应继续分开。

## 证据

- [CUDA 实测与已修复 checkpoint 误差](CUDA_ACCURACY_REPORT.md)
- [手机历史 demo 与温控问题](KV_MANAGER_DEMO_REPORT.md)
- [手机新版交叉编译/离线验证边界](PLK110_ADMISSION_VALIDATION.md)
- [本次 Host 复现源码、输出与 ABI 尺寸证据](V1_DESIGN_GAP_EVIDENCE.tar.gz)

复现程序使用 synthetic/mock 模型，不是 CUDA/手机数值或性能评测。`sizeof(Slot)` 与 640 MiB 为当前 Host ABI 下的尺寸测算，未运行 2048-token 压力测试。本轮没有修复 A04/A05，只形成了可复现问题与建议方案。
