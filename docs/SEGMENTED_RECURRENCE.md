# 分段循环执行与 KV 恢复

2026-12-12。系统实现采用 Dory 的输入块、循环块、输出块结构。Ouro 保留已接通的设备计算图。分段模型走相同的 `HeteroLoopRuntime`、`InferenceSession`、`KvManager`、主队列和恢复队列。验证使用[确定性算子](../tests/test_modules.cpp)，尚未接入真实 Dory 的权重、算子或设备图。现有设备 CLI 和 Ouro 轨迹回放会拒绝分段配置。

## 执行合同

按一组 Attention 与 MLP 统计层数。[ModelLayout](../src/runtime/model_layout.h) 给出输入层数、循环层数、输出层数、活动轮数、hidden 宽度、缓存模式与注意力窗口。以 [Dory 原论文](https://arxiv.org/html/2611.03998v1)和 [Transformers 的缓存说明](https://huggingface.co/docs/transformers/model_doc/dory)为结构依据。

| 项目 | Ouro | Dory 结构 |
|---|---|---|
| 输入 / 循环 / 输出层 | 0 / 24 / 0 | 8 / 20 / 8 |
| 活动轮数 | 4 | 1–4，元数据上限仍为 4 |
| 持久 KV 层数 | 96 | per_loop 为 16 + 20 × R，last_loop 为 36 |
| 当前 token 退出依据 | logits、可选 gate 等 | 归一化循环表示的变化，或指定固定深度 |
| 续跑 checkpoint | 1 份 FP32 hidden | 输入块输出 x 和循环状态 h，每份 2560 个 FP32 数，共 20 KiB |

适配器实现 [RunPrelude、RunCore、RunCoda 和 RunHead](../src/runtime/recurrent_adapter.h)。输入块仅在新 token 和丢失边界后的重放调用。每次 Core 接收 x 与前一轮 h，具体归一化、输入注入、注意力和权重运算由适配器提供。输出块在最终读出或 FullRepair 时执行。修复不能采样、发布第二个 token 或再次调用工具。

模型布局由 Profile 决定。注册时主、次后端和 Profile 必须匹配。以下是三轮示例中的模型字段，供嵌入式调用者构造 Profile。

```json
{
  "architecture": "dory",
  "physical_layers": 36,
  "loop_count": 3,
  "block_count": 76,
  "hidden_dim": 2560,
  "recurrent_kv_cache_mode": "per_loop"
}
```

在原有时间表外，还需提供 `prelude_L512`、`prelude_L2048`、`coda_L512`、`coda_L2048`。循环耗时使用原有主队列单轮及次队列批量字段。若另提供逐深度解码耗时，其值应已包含输入与输出块。测试表使用归一化占位值。生产适配器还需按实际模型填入每层 KV 宽度并验证设备支持。

## Method 1 与 Method 3

在 `RuntimeConfig.token_exit` 启用 `enabled`，设 `signals="latent"` 且显式提供 `max_hidden_delta`。按需开启 `chunk_router` 与 `joint_scheduling`。最浅 R1 仍需要 `allow_r1_exit`。真实阈值留给后续标定。

1. [Chunk Router](JOINT_CHUNK_ROUTING.md) 选择首次检查轮次，受活动轮数、阶段保护和迟滞限制。预测接口可读取布局、Core 前沿和全深度输出前沿。
2. 当前轮的信号为两份单位化向量间的 L2 距离，范围为 0 到 2。R1 与输入块输出比较，后续轮与上一轮比较。方向未定义时继续，非有限的模型输出会使本次执行失败。到活动上限后结束循环。达到上限本身不能作为低风险证据。
3. 若尚未退出，保留未发布的输入 KV、已经计算的各轮 KV 以及 x 和 h。per_loop 路径可在轮次之间补齐所需历史。只要已读输入、Core 或 Coda 版本有变化，就拒绝沿用旧事务。通过守卫后运行一次 Coda 和 LM Head，提交一个结果。
4. 调度成本分别计入前置、循环和输出工作。预计工具窗口只掩盖允许异步提交的 Core 工作。全深度 Core 没有末轮 checkpoint 时，还需要为 Coda 重放。共享槽即将改写时，后续位置原有的 checkpoint 不再取得续跑抵扣。

## Method 2

[KvManager](../src/runtime/kv_modules.cpp) 为每个位置维护输入版本、Core 已完成轮次、输出版本、输出所用轮次和源 Core 版本。分段路径使用独立的固定块平面、按布局分配的循环平面和统一的单次提交票据。准备阶段冻结需要的前缀，提交时校验会话、代次、版本、来源、形状和可见性。并行发布采用保守的提交序号冲突检查。

| 操作 | 改写范围 | 保证 |
|---|---|---|
| `QueueTargets` | 按最新快照异步派发 Core 补齐 | 返回成功表示目标已接收，实际状态以完成事件和前沿为准 |
| `EnsureTargets` | 同步完成目标及其左侧依赖闭包 | Core 已达到要求。原 Coda 可以保留较浅来源 |
| `EnsureRead` | 对全深度 Strict 请求按原有屏障时限追赶 | 逐位置重建所需的 Core、Coda。仅当 `full_output_prefix` 覆盖请求时通过 |
| `ProbeReference` | 在已通过全深度检查的前缀上执行一次无发布探测 | 取消探测票据，不改变生成历史 |

- **per_loop** 为每轮保存独立的 Core KV。追加更深轮次时保留有效浅层及已有 Coda。若重写某位置的 Coda，后续依赖旧 Coda 的输出缓存失效。
- **last_loop** 每个位置只保留最新的 Core KV，旧轮的物理读请求会被拒绝。提升较早位置时，后续位置的 Core、Coda 及其 checkpoint 保守失效，输入块保留。恢复按从左到右的顺序重读前沿，再决定下一项工作。
- 两种模式分别以自身缓存语义下的全深度执行作为参考。共享槽模式中 `exact_prefix` 表示 Core 达到相应深度的连续范围，不表示浅轮仍有独立的驻留副本。完整读取统一检查 `full_output_prefix`。本版未开放分段模型的跨数值域近似读。

## 验证和后续边界

[远端验证记录](SEGMENTED_CHECKS.json) 记录源码、构建摘要和专项结果。测试算子读取对应层的历史 KV，执行受控的状态变化。两种模式均对照各自的直接全深度路径，逐项检查重建后的输入、循环、输出 KV 及下一次读出的 logits。另覆盖旧事务拒绝、单槽 checkpoint 池、两条异步队列、低内存停止、阶段切换和生成。

检查 JSONL 的 `model_layout`、`token_exit_decision`、`module_repair`、`module_work`。分别核对物理布局、逐轮信号、固定输入重放、尚欠 Core 轮数、待修复输出数和三个固定阶段的实际调用次数。一次恢复只有 Coda 工作时，Core 轮数可以为零。

分段补齐暂用单位置批次，窗口层按逻辑掩码选择历史，物理平面仍按上下文容量分配。真实后端还需要实现分段计算图、权重加载、设备级数值等价和成本标定。潜状态与输出正确性的关系、局部性、MLP、共享缓存失效的质量影响见[后续研究清单](DEFERRED_MECHANISM_EXPERIMENTS.md)。
