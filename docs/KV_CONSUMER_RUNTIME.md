# 消费者驱动的恢复与预算

## 运行时合同

[恢复计划和依赖规则](KV_DEPENDENCY_RECOVERY.md) 仍由共享运行时执行。本轮在同一条路径上加入自动目标选择、轮次和时间预算、统一验收。默认不开启。适用范围是 Ouro 的逐轮 KV 布局，CUDA 和 Android 使用同一份 CLI 源码。两条 CUDA 通道共用同一张卡。

1. **Method 1 决定需求。** Agent 的阶段、受保护参数、Chunk Router 的预设深度和当前 token 的置信度决定读到哪一轮。自动请求只看已提交前缀。受保护字段、Planning、Result Reasoning、未校准输入和动态 token 路径走 Strict。动态续跑在需要更深历史时保留当前 token 的未发布状态，通过原有 `incremental`、`continue_full` 或 `restart_full` 路径恢复。不会因截断请求而降低 Guard 要求。
2. **Method 2 生成计划。** 默认选择最近 `recent` 个位置，自动目标取消费深度和 `max_target_depth` 的较小值。后台还受阶段级 KV 深度限制。Full 取左侧原生闭包，Selected 只恢复指定坐标，Window 从原始目标逐轮向左扩展一次。前三者共享同一套版本检查、后缀失效和 checkpoint 重建。每次异步提交后下一批重新读取权威快照。截断只减少计划恢复的行，Attention 仍读取完整历史。
3. **Method 3 选择合法批次。** 先处理阻塞读取，随后处理显式异步请求，再处理自动预补齐。每个候选根据可用 checkpoint、实际重放宽度、设备角色、QoS、内存、冷却和工具剩余窗口进行准入。联合 Chunk 成本估计使用剩余额度的副本，不消耗真实额度。只有可证明覆盖未来 Strict 前缀的完整计划才计入预计重叠。截断模式、自定义选择或低于全深度的上限暂不计入该收益。

### 选择器

程序通过 `RuntimeConfig::consumer` 开启。默认使用近期位置。可传入只读回调 `select_history` 决定位置和轮次。以下示例选择最后一个历史位置，深度不超过当前自动目标。

```cpp
RuntimeConfig cfg;
cfg.consumer = KvConsumerPolicy::Parse(Json::ReadFile("experiments/consumer/window.json"));
cfg.select_history = [](const KvConsumerSignals & s) {
    return std::vector<KvTarget>{{s.end - 1, s.depth}};
};
```

[回调参数](../src/scheduler/kv_consumer.h) 包括已提交长度、轮次上限、阶段、前后台、各轮精确前沿、上一份已提交的观测、需求预测、工具剩余窗口、QoS 与剩余预算。回调可能被重复调用，应无副作用。越界位置、未来位置、超过上限或零轮均拒绝。显式 `KvConsumerDemand` 仍绑定管理器、epoch 和消费位置。自动目标上限只管自动选择，调用方提供的显式目标由原接口校验。选择器和预算均不能授予近似读资格。

正式混合读取仍要求计划深度路径、已校准低风险和 Bounded 屏障通过。已有 `bounded_slack` 和 `bounded_max_debt` 限制近似祖先范围和总债务，新参数 `bounded_max_round_gap` 限制最大轮差，取值 0–3，默认 3。开启消费者配置时不接受 `best_available`。无法完成选定工作或读取越界时升级为 Strict，设备禁止提交时返回阻塞。过期状态不能读。当前没有训练或自动启用校准器。

## 预算语义

一个被接受的 `StartRequest` 分配一份额度。同一用户轮次内的工具调用、结果 Prefill、提示前缀对齐、重试、主队列和次队列共享额度。未提交请求、重复事件和阶段切换均不能补充额度。

| 配置 | 含义 |
| --- | --- |
| `dependency`, `lookback` | `full`、`selected`、`window`。四个整数分别对应 R1–R4 的额外回看位置数，非窗口模式要求全部为零 |
| `recent`, `max_target_depth` | 默认选择的最近位置数、自动恢复最高轮次。每个位置的必要低轮仍需完成 |
| `tool_wait_only` | 为真时只在工具等待阶段自动预补齐。设为假还可依据阶段和未来需求提前提交，仍遵循 `timing_policy` |
| `max_optional_rounds` | 每轮对话可选计算的 Token-Rounds 硬上限。按实际请求宽度预扣，缺 checkpoint 时从 R1 计费。取消的批次不退款 |
| `max_optional_ms` | 每轮对话可选后端服务时间的准入额度。按预测值预扣，完成时按实测后端耗时补扣超出部分。为零时禁止可选图 |
| `max_wait_ms` | 单次前台截断恢复的等待准入限制。每次提交前用已等待时间加预计图耗时检查。为零时不启动同步可选图 |

设备图不可中途抢占，时间额度无法保证硬实时截止。CUDA 配置中的调度成本是占位值。读屏障要求的精确恢复、显式同步 Full、Prefill 和前台解码单独记账，始终遵守设备、内存和温控准入。轮次或服务额度归零后停止轮询可选计划，实际等待读取仍能唤起调度。

`consumer_turn`、`consumer_plan`、`consumer_reserve`、`consumer_settle`、`kv_consumer`、`consumer_guard` 和 `kv_work` 记录计划、预扣、结算和执行。预扣量可能大于执行量。可选和强制恢复计数是原始主通道、次通道和同步追赶计数的分解，不能再加到 `total_rounds`。`strict_wait_ms` 和 `optional_wait_ms` 统计进入有缺口的同步 `EnsureTargets` 后的协调线程等待，可能与设备耗时重叠。应用级工具返回等待另见 `agent_tool.strict_ms`。

## 统一入口

使用 [CUDA 隔离构建](CUDA_ACCURACY.md)。在指定的远端工作区运行，标签需唯一。

```bash
cd /home/yuanyiyan/heteroloop_cuda_accuracy
python3 -Bu tools/run_cuda_accuracy_suite.py \
  --suite consumer --build-label cuda-build-3b9eed5 \
  --gpu-uuid GPU-3fe63c80-9f4f-2642-6ba5-bb3da949e9ca \
  --label consumer-3b9eed5-repro
```

驱动检查模型、二进制和输入哈希、独占锁、显卡空闲状态、温度与逐图准入。输出包含每个场景的 JSONL、控制台日志、设备采样、退出状态及统一 `suite.json`。验收逐轮重放预算流水，检查实际算过的位置、精确重建、同 token 续跑、工具调用、关键字段和原生 Prefill。使用 `--experiment custom --consumer-config experiments/consumer/window.json` 可在共享 CLI 的 `agent`、`generate`、`unit`、`e52_toolwait`、`accuracy` 的 completion 或 repaired_prefix 路径复用。基准参考模型不加载候选配置。现有 B0–B5 保持原样。

## RTX 4090 功能验收

2026-12-12，`flint-1058`，受测源码 `3b9eed5`，Ouro-1.4B Q4_0，FP16 KV，容量 512。[机器可读摘要](KV_CONSUMER_CHECKS.json) 和 [原始日志](KV_CONSUMER_EVIDENCE.tar.gz) 包含构建与运行记录。新套件通过 8/8 项，GPU 采样最高温度 38°C。仅在云端执行，无 Windows 本地实验或手机测试。

同一版本通过 159/159 项 CTest、12 个桥接翻译单元语法检查、原有 `recovery` 1/1 项和 `accuracy` 13/13 项。三套 CUDA 功能检查合计 22/22，采样峰值 39°C。验收完成后两把锁均已释放，目标卡显存占用 1 MiB，利用率 0%，温度 35°C。

### 五个固定前缀检查

同一段历史的 19 个位置都在 R2 早退，前台共 38 轮。验收驱动提供 1000 ms 模拟工具等待窗口，后台限制为单位置批次。返回时强制重建完整 R4。下表的轮次单位是一个位置执行一次 Loop，时间为单次检查的观测值。

| 配置 | 实际后台位置和轮次 | 后台轮数 | Strict 追加轮数 | 总轮数 | Strict 同步等待 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| [Full](../experiments/consumer/full.json) | 0、1 各 R3/R4 后用尽预算 | 4 | 34 | 76 | 124.415 |
| [Selected](../experiments/consumer/selected.json) | 18 的 R3/R4 | 2 | 38 | 78 | 132.994 |
| [Partial](../experiments/consumer/partial.json) | 18 只到 R3 | 1 | 38 | 77 | 156.272 |
| [Window](../experiments/consumer/window.json) | 16–18 的 R3 和 17–18 的 R4 | 5 | 38 | 81 | 137.147 |
| [零服务预算](../experiments/consumer/no_time.json) | 无可选恢复 | 0 | 38 | 76 | 134.399 |

五次切回 Strict 后，每次的 **7,471,104 个 FP16 KV 元素和 49,152 个 FP32 探针 logits** 均与同一输入历史的 Full R4 逐位一致。前缀精确补齐能推进 Strict 前沿。截断补齐在这些输入上没有推进精确前沿，强制切回时额外产生 1、2 或 5 轮工作。这里检查失效和重建，不推断任务质量或加速比。

初次运行 `5e32a1f` 在预算耗尽后仍随资源采样重复规划，Full 和零服务预算分别记录 159、170 次拒绝。最终版本在额度归零时停止可选计划，两个场景都只记录 1 次预算拒绝。必需的 Strict 恢复正常完成。

### 动态读取和真实工具

- 零可选预算下的固定输入置信度检查提交 21 个位置，R2、R3、R4 分别为 5、2、14 个。3 次因历史不完整而暂停，3 次原地续跑，未丢弃前台计算。
- 联合 Chunk 路由的自由生成输出 8 个 token，发生 1 次暂停与原地续跑。该路径和固定输入检查都未放行未校准的混合历史。
- 两轮 Agent 通过模型输出及语法约束实际调用 `add(7,5)`、`mul(12,3)`、`add(36,4)`，回答依次为 `36` 和 `40`。56 次受保护预测全部为 R4，3 次结果 Prefill，原生 Prefill 共 224 个 token，5 次联合 Chunk 规划。第一轮两次工具共享 5 轮额度，共预扣 3 轮。第二轮重新分配后预扣 2 轮。
- 三次本地算术工具等待分别为 0.452、0.250、0.293 ms。在这次运行中，5 轮预扣只有 1 轮后台完成，另 4 轮由前台 Strict 补齐。调度时可选工作可能在执行前被撤销。工具耗时与 GPU 调度的相对顺序会随运行改变。

GPU 验收未伪造校准标记，所有正式读取都使用精确历史。已校准的混合出词及因轮差、时间、轮数和前台保护触发的回退使用云端模拟后端单元测试覆盖。近期位置只是可替换的初始选择器，尚未研究哪些位置最有价值，也没有开展窗口、质量或性能扫描。
