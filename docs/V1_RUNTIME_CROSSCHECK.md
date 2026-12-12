# HeteroLoop 单会话系统复核

2026-12-12。检查起点为 `0817816`，修复提交为 `f867646` 和 `74b3089`。依据用户提供的 V1.0 论文方案 §6–13、[详细设计](HeteroLoop_V1_Detailed_Design.md) §3–9、[分段循环约定](SEGMENTED_RECURRENCE.md)。[复核记录](V1_RUNTIME_CHECKS.json)列出测试、源码摘要和二进制摘要。

**结论**　Ouro 的单会话执行路径已经能把 Chunk 起始深度、当前 token 判定、历史 KV 恢复、设备准入与工具事件连起来。手机启用原生 Strict 时，后台补齐的主要机会是利用等待窗口在 HTP 上提前计算。把这条路径描述为已实现并验证 Adreno 与 HTP 的并行加速会高估现状。CUDA 双队列能复用控制逻辑，但共用一张卡。Dory 的分段执行目前只验证到确定性算子。

## 本次修正的行为

在 flint-1058 上，将同一套新测试分别链接到修改前后的运行时。两个 Debug 构建的测试、CMakeLists.txt、配置、实验输入和 Profile 均逐文件核对一致。十个针对性用例在 `0817816` 上均触发失败，在 `74b3089` 上均通过。每个用例在首个失败断言处停止，不能据此把一项失败解释为逐一复现了它覆盖的所有分支。

另在 `cuda-accuracy` 构建执行完整 CTest，131/131 通过。选出八项涉及读优先级、抢占、混合深度重建和事务的用例，各重复二十次，160/160 通过。flint-1063 交叉编译通过 `heteroloop`、`heteroloop_replay`、`heteroloop_android_cli` 和 `htp-v81`。本轮没有执行 Windows 本地测试、GPU 模型推理或手机运行。测试用时仅描述测试进程，不能用来推断模型速率。

| 优先级 | 修复前的风险 | 当前约束和对应测试 |
|---|---|---|
| 高 | 近似消融配置可改写未校准的 Strict 请求，连空历史或已经修好的历史也可能无法通过。前一 token 的低风险信息还可能带入工具结果阶段 | [读屏障](../src/scheduler/barrier.cpp)仅在明确低风险时放宽。Planning 和 Result Reasoning 的运行时读取强制原生 Strict。Best Available 也检查跨后端权限。覆盖 `barrier_policy`、`resource_boundaries` |
| 高 | Span 部分完成后，队列把起点直接前移。先完成的近似前段在后续 Strict 升级时可能丢失，后段又被最早缺口挡住 | [债务队列](../src/scheduler/debt.cpp)保留独立的已完成前段。近似结果可重新升级，精确结果在失效后可重开。回放单独统计注册时的 Span 数，避免批次拆分改变消融指标。覆盖 `debt_policy` |
| 高 | R1 物化为 R3 的依赖被后继读取后，后继 R3 再复制到 R4 会把继承的最大轮差 2 写成 1 | [KvManager](../src/runtime/kv_manager.cpp)保留继承轮差与当前轮差的最大值，同时传播最早近似位置。覆盖 `token_exit_round_ancestry` |
| 高 | 调度器只用布尔值表达部分阻塞读。无关预取可能继承 RED 下的准入权限，工具返回或超时后仍可能启动待准入图 | [运行时](../src/runtime/engine.cpp)绑定实际读契约、位置、轮次、历史代际与剩余有效期。每次调度重新查读屏障，阶段切换、终止或超时撤销未提交图。已提交图按完成边界回收。覆盖 `resource_expiry`、`token_exit_bounded_priority`、`token_exit_reader_priority`、`resource_revocation` |
| 高 | 不带预测时间的 ToolIssued 可以携带错误阶段，StageChanged 能绕开工具等待。旧事件还可能先污染阶段，再触发时钟异常 | [事件适配器](../src/agent/adapter.cpp)将发起与 TOOL_WAIT、匹配返回与 RESULT_REASONING 绑定。每次只允许一个未返回调用，同一回合可串行调用。接受事件前检查时间，重复事件幂等。容量用尽时直接返回 Blocked。覆盖 `agent`、`resource_boundaries` |
| 中 | 分段模型的 Core 达标后，Coda 仍缺失时，后续提示可能抢先进入恢复队列 | 严格读保留优先级，直到独立的输出前缀也通过，或读请求过期。Core 可后台补齐，Coda 仍由前台严格追赶。两种缓存均覆盖 `modules_reader` |
| 中 | 负的 hidden 变化量、负的远距注意力或越界概率可能被当作高置信度 | [当前轮守卫](../src/runtime/token_exit.cpp)和[历史特征守卫](../src/scheduler/router.cpp)拒绝所用特征中的非法值。覆盖 `token_exit_signals`、`router_policy` |

状态失效有明确的工程含义。历史来源改变后，使用旧来源的后继失去相同历史下的 Strict 证明。保守失效保障的是可验证性。旧 KV 会让任务质量下降多少、能否延迟重建或接受部分近似，仍需[单独的配对实验](DEFERRED_MECHANISM_EXPERIMENTS.md)。

## 对照三条主线

### 1. 输出深度与当前 token

- [联合配置](../experiments/token_exit/joint_chunk.json)需配合 [custom 策略](../configs/token_adaptive.json) 及 `--token-exit-config` 显式启用。示例最浅 R2，熵上限 3.0，原始前两名 logit 差下限 0.15。任一阈值没有通过就保留该 token 的 FP32 状态，再算下一轮，最多 R4。最后只采样、提交一次。受保护位置可直接全深度执行。B0–B5 设备矩阵保留固定深度对照。
- [Chunk 成本](../src/scheduler/chunk_cost.cpp)估算一个边界 token 在未来一次 Strict 读下的成本，包括当前必须补的历史、缺失 checkpoint 的重放、预测窗口能覆盖的工作、资源压力和可选的质量风险。Chunk 设定尝试退出的最低轮次。示例中的 40 ms 是事前提示，模拟等待 400 ms 不会作为联合策略的事前答案。
- [真实桥接](../src/backends/llama_cpp/device_backend.cpp)分开标记当前轮信号与历史低风险校准。能按当前轮 logits 判定，历史低风险校准仍为 false。单独打开普通 adaptive 标志不等于启用同 token 续跑。默认策略没有训练好的风险模型、工具时长分布或跨整个 Chunk 的多步预测。局部性与 MLP 仍属后续研究。

### 2. 哪些 KV 要补，怎样恢复

- 输出深度决定当前算到哪里。读者或显式目标可要求更深的历史，阶段上限只约束可选工作。示例中 Tool Call 可选补到 R3，Final Response 补到 R2，Tool Wait 可到 R4。若当前 token 从 R2 升到 R3，则增量路径先恢复它实际需要的 R3 历史，验证未发布的读集后续算。
- [闭包计划](../src/scheduler/kv_recovery_planner.cpp)从右向左传递所需深度，执行按最早缺口从左向右推进。检查点匹配则续算，否则按已提交的输入重放，不重发 token 或工具调用。队列允许一个后台批次在途。默认原生 Strict 不使用 Adreno 结果充当 HTP 参考。
- 同一轮被更早位置改写时，Ouro 保守失效相关轮次后缀。分段模型区分输入块、循环块与输出块。共享 last_loop 槽被覆盖后，后继核心轮和输出都可能需要重建。完整输出的判据是 `full_output_prefix`。按层精细读集、跨会话合批、8K 分页和自动预测每个位置的未来需求都未交付。原方案 §7.2 也允许首版先用阶段和显式目标。

### 3. 异构调度与设备证据

- [准入器](../src/scheduler/coordinator.cpp)按来源、可用内存、时间窗口、占用和 KV 字节预算筛选队列与批量。RED 停可选补齐，真实阻塞读可在主队列单位置追赶。URGENT 停新提交。撤销在设备提交前生效，运行中的图无内核级抢占。读超时以调用方传入的等待时长判定，调度时钟还限制后台优先权的寿命。
- [Android 资源反馈](../src/platform/android/probes.cpp)有帧样本和 HTP 膨胀率接口。实际使用需要前台应用提供有效样本和匹配基线。设备路径在证据缺失时降到保守档。每批还经过[独立安全准入](../src/runtime/device_admission.cpp)。成本模型没有覆盖全部权重、激活和驱动流量。
- 论文 §8.5 中的主解码迁移仍缺失。手机解码固定 HTP，当前 [SM8850 工厂](../src/platform/sm8850/device_factory.cpp)拒绝开启未经校准的跨后端 Strict。联合早退主线登记的是 Strict 任务，正常手机配置不能据此宣称 GPU 帮它完成原生补齐。CUDA 的次队列在相同参考域内提供另一条恢复路径。
- §9–12 仍采用 Scheme A、连续 FP16 KV、最多 2048 个位置、驱动预算与可见驻留核对。已有 DMA-BUF 导入和复制到私有平面的路径。持久增量镜像、物理权重共享及端到端零拷贝收益没有在本次验收。

## 建议的系统交付顺序

1. 给[五阶段生成入口](../src/runtime/generation.cpp)接入工具 schema、受保护槽位与真实的多轮调用驱动。现有应用回调可以校验和处理一次工具调用，设备 CLI 仍使用提供的结果文本。保持调用身份和副作用只提交一次。
2. 在手机接入有时间戳的前台数据源和按图形状匹配的干净基线，分别记账 HTP 自补、Adreno 近似补齐、排队、同步与浪费。先确保资源状态与真实执行相符。
3. 再接入真实 Dory 算子和权重，分别核对两种缓存与原生全深度参考。当前设备 CLI 只支持 Ouro。训练路由器、跨后端数值容差与局部性实验另行安排。
