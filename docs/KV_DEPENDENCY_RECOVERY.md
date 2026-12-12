# 消费者驱动的 KV 恢复接口

后续版本的[消费者自动选取与恢复预算](KV_CONSUMER_RUNTIME.md) 已接入 Agent、Chunk Router、Token Guard 和资源调度。本页保留显式请求接口和 `c741590` 的历史验收。

适用范围是 Ouro 的逐轮 KV 布局。现有调用默认使用完整因果闭包。分段布局继续使用原有模块恢复，不接受截断请求。这里的截断只限制需要重新计算的位置。每层 Attention 仍读取完整的因果历史，缺少的深轮行可从同位置最近的已计算浅轮复制。当前没有跳过任何注意力页，也没有训练重要性预测器。

## 运行时接口

应用在发起消费前决定目标位置和目标轮次。[KvRecoveryPlanner](../src/scheduler/kv_recovery_planner.cpp) 合并重复目标并生成连续区间。[HeteroLoopRuntime](../src/runtime/engine.h) 负责选择执行通道、提交、等待和重试。[KvManager](../src/runtime/kv_manager.cpp) 仍是版本、来源和严格可读性的唯一判定点。

| 依赖策略 | 计算哪些位置 | 达成条件 |
| --- | --- | --- |
| `KvDependencies{}` | 每个目标的完整左前缀，重叠目标只处理一次 | 同域原生精确前沿覆盖目标 |
| `KvDependencies::Selected()` | 指定位置及该位置必需的低轮 | 目标轮实际计算完且版本有效，复制行不计 |
| `KvDependencies::Window({0,0,2,1})` | 原目标及 R3 前两个、R4 前一个位置 | 窗口内各目标实际计算完且版本有效 |

窗口单位是目标之前的位置数，不包含目标本身。每个窗口只从调用方给出的目标扩展一次，跨窗口取并集。某个位置需要 R4 时，该位置的 R1–R3 也要完成。窗口左端在 0 截止。提前退出位置已有 H₂ 时可续跑 R3/R4，缺失或过期则重放原先提交的输入，不向用户发第二个 token。

### 按需解码

```cpp
const auto s = runtime.snapshot();
if (s.length >= 3) {
    KvConsumerDemand demand(s, {{s.length - 1, 4}},
                            KvDependencies::Window({0, 0, 2, 1}));
    auto out = runtime.AdvanceStep(input_token, router_input, &demand);
    // Only StepStatus::Produced carries a committed prediction.
}
```

- 需求绑定到管理器、前缀代际和消费位置。换会话、截断前缀或已经出词后复用旧需求会得到 `Blocked`。同一前缀的恢复提交允许更新版本，执行前使用最新快照重算。
- 当次输出深度决定读取上限。只有显式提供需求、已有校准低风险证据、通过前台保护和现有读屏障时，计划深度解码才允许消费混合历史。默认先检查 Bounded 的窗口、总债务和轮差，显式策略覆盖遵循既有屏障配置。边界不通过时转为原生追赶。调用方不能通过恢复请求授予校准资格。
- 受保护的参数、Planning、Result Reasoning、未校准输入和同 token 置信度续跑都保留严格历史读取。尚无校准预测器自动开启混合读取。传入完整模式的正式消费者会补齐当前读取所需的全部历史。没有显式需求时保留既有入口。
- 通过混合历史计算到 R4 的输出仍可能欠原生深轮 KV。运行时按实际精确深度登记此项工作，不把近似 H₄ 伪装为 H₂。后续严格重建只重放已提交输入，不回滚已输出的文本。

### 提前恢复和同步恢复

```cpp
const auto s = runtime.snapshot();
const auto dep = KvDependencies::Selected();
std::vector<KvTarget> targets = {{3, 3}, {7, 4}}; // requires length >= 8
runtime.QueueTargets(targets, s.prefix_epoch, dep);
// Drive Tick or ObserveResources as before. Check the actual snapshot.
bool computed = runtime.EnsureTargets(targets, s.prefix_epoch, dep);
bool strict = runtime.EnsureTargets({{7, 4}}, s.prefix_epoch);
```

- `QueueTargets` 替换尚未发出的请求。已发出的批次保留原来的策略。实际在等待读的消费者优先。异步执行沿用现有的准入、冷却、批次限制和单个在途恢复批次。队列接受不承诺完成，调用方可在每个批次后用 `KvRecoveryPlanner::Plan` 检查剩余工作。
- `EnsureTargets` 在协调线程同步推进，不持有 KV 管理器锁等待设备。Strict 追赶可以接收同一参考域中与当前首段匹配的在途完整恢复，随后从已发布版本重新规划。对于不兼容的次队列任务，沿用撤销、等待与重验流程。
- `PrepareFallbacks(end, depth, epoch)` 填充失效导致的缺口。若没有合法源、代际不匹配或仍有在途图则失败。已有行不改写，空操作不推进版本。正常消费者由运行时调用此步骤。诊断调用方可显式使用 `PreviewMixed`，其票据不能提交，不修改输出序列。原有 `ProbeReference` 始终要求精确历史。

## 一致性与失效

1. 同步和异步路径均通过原有的票据、设备准入、快照、设备同步与单写者发布。归属和 epoch 变化拒绝旧请求。实际提交校验读写集，调度器不能自行宣称精确。
2. 对每个缺口复制同位置最深的可用低轮计算值。只使用有效、同代际、同参考数值域的行。复制的行标记为 `computed=false`，新的混合计算行是 `computed=true`，但继承祖先的近似范围。两者都不能仅凭存在就推进精确前沿。
3. 旧位置的高轮更新后，仍采用保守的后缀失效。即使首次规划时位置 18 已经算过，之后更新位置 16 的 R3 也可能使位置 18 的 R3/R4 作废。每次截断恢复提交后按新快照重算未满足目标。同步按位置推进，异步可合并相邻区间。
4. 近似计算不会替换已有的严格 hidden checkpoint。若缺少所需的严格边界，允许固定输入重放。切回 Strict 后不会相信近似历史产生的 hidden。没有开放过期后缀读取，也没有宣称局部窗口内的 KV 是精确结果。
5. `requested_missing` 和 `closure_missing` 是快照上的逻辑缺口，`full_missing` 给出相同目标的严格闭包缺口。三者不包含后续失效、重放或设备开销。`truncated_rounds` 统计实际提交的截断策略轮次，是 `catchup_rounds` 或两类后台轮次的子集。不要再加到 `total_rounds`。`fallback_copies` 只计填洞复制，普通早退时原本的浅轮复制不在这个计数里。`approximate_targets` 按每次提交的近似位置累计，重建同一位置会再次计数。

## 功能验收

源码 `c741590`，flint-1058 的单张 RTX 4090，Ouro-1.4B Q4_0、FP16 KV、容量 512。用一条固定历史检查状态转换。[检查摘要](KV_DEPENDENCY_CHECKS.json) 和 [原始记录](KV_DEPENDENCY_EVIDENCE.tar.gz) 包含重放依据。未做重要性排序、质量阈值、窗口大小或性能探索。

| 步骤 | 实际检查结果 |
| --- | --- |
| 19 个位置均在 R2 退出 | 38 个前台 Token-Rounds，保存原生 H₂ |
| 同步请求位置 18 的 R4 | 新增 2 轮，只有一个位置实际计算了 R3 和 R4 |
| 异步请求同一目标，R3 回看 2、R4 回看 1 | 次队列执行 5 轮。位置 16 的 R3、17–18 的 R3/R4 完成，18 重新生成 |
| 两次读取混合历史 | R1/R2 版本保留，Strict 均拒绝。预览各返回 49,152 个有限 logits，均未发布 |
| 切换 Result Reasoning 并要求完整历史 | 与 Full R4 对照的 7,471,104 个 FP16 字和 49,152 个 FP32 探针 logits 逐位相同 |
| 匹配在途工作 | 转入 Strict 时复用位置 0 的同域异步补齐。最终共 83 轮，其中 7 轮是先前的近似恢复。没有丢弃的恢复轮次，也没有固定输入重放 |

这里有意先做两次混合恢复，再强制重建精确历史。严格端到端的 76 轮外额外执行了 7 轮，不能据此声称减少计算或保持任务准确率。首次联调曾在转为 Strict 时撤销已经启动的相同恢复，额外浪费 2 轮，最终版本通过接收兼容任务修复。较晚目标因较早位置更改而重建属于依赖失效，与这项重复调度不同。

验证采用共享运行时和真实 llama.cpp 前向。GPU 的混合读取只验证不能发布的预览，正式混合出词、过期需求、超界兜底、两条异步通道、checkpoint 不足、同 token 升深及取消边界由云端 CTest 覆盖。未用伪造的校准标记在真实设备上放行混合输出。当前调用方仍需提供目标。默认 Agent 没有启用自动稀疏选择。未执行 Windows 本地实验、Android 构建或手机验证。

云端 CTest 通过 154/154 项，llama.cpp 桥接的 12 个翻译单元通过语法检查，原有 CUDA 回归通过 13/13 项。新增的 `recovery` 套件单独验收上表的恢复过程。

### 复现

沿用[云端隔离构建流程](CUDA_ACCURACY.md)。在已构建相同源码的授权工作区执行以下命令，结果标签应未使用过。驱动检查模型、构建身份、独占锁、GPU 空闲和温度。

```bash
cd /home/yuanyiyan/heteroloop_cuda_accuracy
python3 -Bu tools/run_cuda_accuracy_suite.py \
  --suite recovery --build-label cuda-build-c741590 \
  --gpu-uuid GPU-3fe63c80-9f4f-2642-6ba5-bb3da949e9ca \
  --label recovery-c741590-repro
```

共享 CLI 的 `--accuracy-kind recovery_contract` 要求 custom、固定 R2、on_demand、开启后台恢复且无动态退出配置。验收驱动选择一个足够长的输入，把异步批量设为 1 以检查每次重规划。这个验收入口不决定应用的恢复策略。真实应用通过上面的 C++ 接口提交目标。
