# 单 token 置信度早退与续跑

2026-12-12。手机与 CUDA 共用 `InferenceSession::AdvanceAdaptiveStep`、`TokenExitPolicy`、KvManager 事务、提交 owner 及底层 llama bridge。通过配置可将 [Chunk 默认深度和当前 token 守卫](V1_IMPLEMENTATION_STATUS.md) 组合使用。后续研究依据见 [局部性研究笔记](CHUNK_LOCALITY_RESEARCH_NOTE.md)。

初版 83 项 Host 回归、19 项 CUDA 执行/系统检查见 [初版测试报告](TOKEN_DYNAMIC_EXIT_REPORT.md)。按轮恢复、暂停续跑与失效对照见 [新版设计](KV_RECOVERY_DESIGN.md) 和 [实验报告](KV_RECOVERY_REPORT.md)。

## 执行合同

1. 当前 token 先执行融合的 `0→min_depth` 图，读取**该 token、该轮**的 entropy/margin、可用 gate、相邻轮 hidden 相对 L2 变化；远距注意力仅在配置要求时采集。
2. 信号满足退出策略则选择当前深度。否则继续 `d→d+1`，保留 FP32 hidden、跳过 embedding，并计算当前轮 head/特征；最多 R4。
3. 中间轮的 KV 和输出不发布。最后将累计 R1…Rd 切片一次性提交，采样结果只对外返回一次；此后才登记剩余 KV debt。
4. 每段均经过原 owner 和平台准入。升深只读取本域原生 Strict 历史，不因 logits guard 通过而授予近似 KV 读取资格。
5. KvManager 延长事务时先校验旧输入、目标和版本。仅缺下一轮历史时，默认保留未发布结果，在锁外补到所需轮次，再次校验原票据。依赖版本改变或校验失败时撤销候选，调用方可在 Strict 追赶后从原输入重试。先前的候选不会输出。

`token_exit_decision` 记录各候选轮的信号、来源、继续/退出原因和累计图时间，`output_committed=false`；只有成功提交才出现 `token_output_commit`。重复 StepKey 返回精简回执，不重跑、不再次输出，也不承诺保留 logits/hidden/完整 GraphRequest。缓存不再为每步保留全量 snapshot/read-set。

## 配置与质量边界

原有 57 个调度参数保持不变，新增独立的 `--token-exit-config FILE`。要求 `--experiment custom`、adaptive_depth=true、fixed_output_depth=0、htp_full=false。min_depth=1 还需要 `--allow-r1-exit true`。Planning/Result Reasoning 在阶段保护开启时直接 R4；Tool-Wait 不生成。

退出策略格式为：

```json
{
  "schema_version": 1,
  "min_depth": 2,
  "signals": "gate_and_logits",
  "max_entropy": 3.0,
  "min_margin": 0.15,
  "min_exit_prob": 0.8
}
```

可选 `max_hidden_delta`、`max_far_attention` 增加对应守卫。缺失、无效、错误位置/轮次的必需信号不能触发早退。默认 `conservative_gate.json` 要求 gate 和 logits 均通过。当前 GGUF 路径 gate 缺失时继续到 R4。

历史缺口的可选字段 `history_repair` 默认为 `incremental`，只补到所需轮次并尝试续跑。消融 `continue_full` 补到 R4 并尝试续跑，`restart_full` 复现撤销候选后全深追赶的旧行为。三个策略使用相同的 logits 判据。

`experimental_logits.json` 显式使用当前轮 entropy/margin，不依赖缺失 gate，适合验证动态执行和测量输出变化。**这些是实验阈值，没有训练好的 Joint Gate 或 held-out 质量校准；日志始终 `quality_calibrated=false`。** 退出不等于保证任务正确，不能把此配置的 smoke 通过当作质量验收，也不改变手机 GPU Strict 禁令。

gate 使用当前轮单值阈值，不声称已复现 Ouro 累计退出概率的完整原生策略。Native Gate baseline、模型导出检查及任务级风险标定仍需单独完成。

`force_continue.json` 使用不可达到的浅退条件，配合 min_depth=1 验证 R1→R2→R3→R4 与融合 Full R4 的一致性。它是执行正确性诊断，不是自适应性能策略。

## Chunk 默认深度

旧配置保留逐 token 模式。[stage_chunk.json](../experiments/token_exit/stage_chunk.json) 选择 `chunk_router=true`。阶段变化重新起窗。首次从 `min_depth` 开始，窗口内若某 token 升深，后续 token 的起始深度一并提升。降深需要到达 Chunk 边界、危险锁已解除且满足平稳窗口，每次最多下降一轮。受保护的输出强制 R4。到达 R4 时即使缺失 gate 也可以提交，但缺失必需信号的 R4 不能作为低风险观察。执行失败或等待历史期间，路由器状态不前进。

选择 [joint_chunk.json](../experiments/token_exit/joint_chunk.json) 后，运行时在边界自动根据历史闭包、预测工具窗口与前台资源状态计算起始深度，详见[联合决策](JOINT_CHUNK_ROUTING.md)。旧调用方仍可在关闭联合模式时通过 `RouterInput.has_cost_estimate=true` 显式提供代价。调度层 `chunk_size` 控制决策周期，`tool_call_kv_depth` 和 `final_response_kv_depth` 独立控制可选预补齐的目标上限。后两者均默认 4，不限制 Strict 追赶。

## 共享 CLI

CUDA 使用已明确选择的设备 mask，沿用独立工作目录、私有 cache、VRAM/host 账本与运行锁：

```sh
./build/cuda-accuracy/heteroloop_cuda_cli --model models/ouro-q4.gguf --capacity 512 \
  --mode accuracy --dataset-file prompts/accuracy_smoke.jsonl --max-examples 3 \
  --experiment custom --config configs/token_adaptive.json \
  --token-exit-config experiments/token_exit/experimental_logits.json \
  --output token-confidence.jsonl
```

`--mode generate --prompt-file prompts/smoke.txt --max-new-tokens 8` 使用同一 token 路径。Android CLI 参数相同；手机运行仍需经 `plk110_bringup.py` 的型号、独占锁、外来进程、温度与内存检查，不能在未知/离线状态下直接启动。

## 混合深度 checkpoint 重建

后台现在与 primary 一样先检查 checkpoint 的深度、epoch、KV 版本和 Strict 来源。失效、丢失或 batch 内不兼容时，重放固定已提交 token 以重建 KV；不会重新采样或触发工具。重放使用冻结 token/snapshot，无须伪造 hidden 租约；真正 resume 仍必须持有 fence-safe checkpoint 租约。

原 R1→R2 Host 复现现在应在后台独立完成两个位置，不再等到 Strict 读取才同步重建。成功完成原生恢复后归还原 checkpoint；近似来源仍按原有合同处理。

## 资源与待完成工作

单 token 最多四段，升深时的事务冲突不在内部无限循环。CPU staged result 预留 4 MiB 有界 envelope，随返回结果生命周期释放；设备 workspace/图缓存继续由原平台管理。

仍需实现自动结构化参数识别、语义分段、基于工具历史的窗口预测与完整成本标定。训练和风险标定另列于[后续研究清单](DEFERRED_MECHANISM_EXPERIMENTS.md)。Chunk 方法应分开研究输出风险的局部性与 KV 需求的持续性，并计入依赖闭包和重建工作。
