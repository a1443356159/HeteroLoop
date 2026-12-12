# Chunk 起始深度与 KV 补齐的联合决策

2026-12-12，代码 `87d9a1c`。对照 V1.0 §8.2 和[详细设计 §3.2、§5](HeteroLoop_V1_Detailed_Design.md)。Android 与 CUDA 走同一条执行路径。

**Chunk 决定先算到哪一轮，当前 token 的置信度决定能否退出。** 例如窗口默认 R2，某个位置 R2 的熵超过阈值，运行时会保留这个 token 的 FP32 hidden 和未发布的 KV，按需把历史补到 R3，重新校验读集，再从 R2 续算到 R3。若置信度仍不足则继续到 R4。只有最终结果会发布。R2 通过时，该位置未来的 R3/R4 需求仍由 KV 管理器独立跟踪。

## 开启与兼容性

共享 CLI 的参数片段如下。设备锁、温控、进程检查、模型和平台选项沿用原有执行入口。

```text
--mode generate --experiment custom --capacity 512
--config configs/token_adaptive.json
--token-exit-config experiments/token_exit/joint_chunk.json
--prompt-file prompts/agent_tool_8.txt --tool-call-tokens 8
--tool-result-file prompts/tool_result.txt --tool-window-ms 400
--max-new-tokens 16
```

- [示例](../experiments/token_exit/joint_chunk.json) 显式启用 `chunk_router` 和 `joint_scheduling`。最浅 R2，熵上限 3.0、margin 下限 0.15。调度策略默认每 16 个位置重估，阶段切换提前重开窗口。Tool Call 和 Final Response 的可选预补齐上限分别为 R3、R2，Tool Wait 可补到 R4。Strict 读取始终能要求更深的原生历史。
- `predicted_tool_window_ms=40` 是示例事前提示，默认 0 表示未知。`--tool-window-ms 400` 只设定该示例的模拟等待时长。联合模式下，生成、工具等待和修复前缀评测的驱动把已提交的预测传给 `ToolIssued`，并在收到返回事件时结束等待。缺预测时不抵扣未来时间。普通 completion 评测没有工具调用，驱动禁用该窗口。
- [stage_chunk.json](../experiments/token_exit/stage_chunk.json) 继续使用原有迟滞和守卫。`RouterInput.has_cost_estimate` 属于旧接口，与联合模式互斥。原逐 token 配置和固定深度 B0–B5 矩阵保持独立。

## 边界处的估算

[运行时](../src/runtime/engine.cpp)在一个未受保护的 Chunk 边界取得已提交的 KV 元数据、最近的 QoS 状态、可用内存、checkpoint 租约和队列状态。[估算器](../src/scheduler/chunk_cost.cpp)只读这些信息，不提交图、不预留内存、不修改偿还进度。它为每个候选起始深度 d 计算

```text
score(d) = decode(d) + mandatory(d) + λ × risk(d)
         + P(未来需要原生 R4) × max(0, future(d) − masked(d))
```

1. **当前解码**按长度桶查逐深度耗时，缺少时以主队列单轮耗时乘深度估计。主队列时间乘最近有效的膨胀系数，最低取 1。没有逐深度输出风险预测时，风险代价留空按 0 计算，当前 token 仍须通过守卫。
2. **历史追赶**由 [KvRecoveryPlanner](../src/scheduler/kv_recovery_planner.cpp) 计算原生 R4 闭包。先为当前 d 计入必须完成的历史工作，再将剩余历史和当前 token 缺少的轮次计入未来恢复。checkpoint 须匹配位置、版本、epoch 与原生来源。缺失时按重放已提交输入计费。池满时也计入未来可能发生的重放。日志中的 `replay_rounds` 表示重算已有轮次的增量，已计入工作量。
3. **未来窗口**仅在 Tool Call 有显式预测时生效。按因果顺序把历史和当前 token 的候选恢复批次交给同一套 [PlanRecovery](../src/scheduler/coordinator.cpp) 试算，所有批次共用一个预算。批量、前台占用、KV 字节、内存、后端资格和冷却均参与判断。冷却只消耗窗口。不能安排的部分按同步主队列追赶估计。
4. **执行限制**由 [GuardedChunkRouter](../src/scheduler/router.cpp) 保留。已有危险锁和平稳窗口限制可选最低深度，代价相同时优先较浅的可选项。窗口内遇到困难立即升深，平稳后只在边界逐轮降低。默认保护 Planning、Result Reasoning 和显式保护位置，Tool Wait 暂停解码。失败或阻塞不会发布新预测或推进 Chunk。

举例说明共享预算。若历史有两个 R2 位置，当前 token 也从 R2 退出，全部有可用 checkpoint，则未来补满 R4 共缺六轮。假设单轮 1 ms、仅主队列、可覆盖 3 ms、未来需求概率 0.5，预计额外等待为 1.5 ms。若改从 R3 起步，历史的两轮必须先完成，无法再从工具等待中扣除。这些是[回归用例](../tests/test_joint_router.cpp)中的归一化输入。

| 运行条件 | 对窗口的影响 |
|---|---|
| 无资源采样、RED、已有恢复或优先读在等待 | 保守地不给可选工作抵扣。URGENT 和设备硬准入关闭时直接阻塞新步骤 |
| YELLOW | 缺证据最多 B1，并计入批间隔。有反馈时最多 B2，次队列冷却期间可比较主队列方案 |
| 关闭后台补齐或使用 on_demand | 未来工作仍计费，可重叠时间为零。periodic 与 fixed_lag 还要满足到期条件 |
| `debt_aware_router=false` | 去掉期望未来等待项，保留当前解码、必须追赶与独立输出风险 |
| Android 与 CUDA | 手机 Strict 估算使用原生主队列。CUDA 同参考域的两条逻辑队列都可参与，实际执行仍须重新准入 |

## 可替换的预测器

`RuntimeConfig::forecast_chunk` 接收 [ChunkSignals](../src/scheduler/chunk_cost.h)，包含位置、阶段、最近已提交的模型特征、各轮精确前沿、资源档位、反馈是否完整及主队列膨胀率。回调返回 `ChunkForecast`，分别给出未来 R4 读取概率、预计工具等待毫秒数和可选的四个退出风险。概率在 [0,1]，窗口在 [0,1000000] ms。非法值在模型提交前被拒绝。回调需无副作用，重试可能在同一位置再次调用。

无回调时使用 `RouterInput.future_demand_probability`。生成路径在 Final Response 取 0，其余阶段取 1。窗口提示仅在 Tool Call 读取。该概率作用于成本和运行时已有的需求阈值，不能授予近似 KV 的读取资格。若应用直接管理 Agent 事件，可在发出工具前读取 `joint_tool_window_us()`，或在事件中提供届时已知的更新预测。

## 怎样核对

在 JSONL 中按会话、位置对齐 `chunk_plan` 与 `chunk_commit`。前者只在成功发布的联合决策边界出现，记录资源证据、原生闭包、预测来源、预算及每个深度的 `eligible`、`score_ms` 和代价分项。后者每个受守卫的 token 都记录起始和最终深度。通过 `token_exit_decision`、`token_output_commit` 核对续跑和唯一发布，再用 `stage_budget`、`recovery_admission`、`recovery_complete` 和 `kv_work` 检查实际提交。

[验证记录](JOINT_CHUNK_CHECKS.json)包含云端 115/115 项回归、其中 10 项联合决策专项，以及 Android arm64、HTP v81 的构建摘要。没有运行手机或真实模型推理。

**实现边界**　每次只对边界 token 和当前历史估算一次未来原生 R4 读取，未预测整段 token 的长度、后续置信度升级、其他应用的负载变化或潜在的解码期并发。批次合并和 checkpoint 保留是基于当前状态的估计。手机逐深度表不完整，CUDA 使用归一化占位成本。配置中的阈值和 40 ms 提示均未标定。局部性、小型 MLP、工具时长分布、提交与传输开销标定，以及任务质量和 QoS 收益留到[后续研究](DEFERRED_MECHANISM_EXPERIMENTS.md)。
