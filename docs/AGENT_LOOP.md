# HeteroLoop 多轮 Agent 执行与基线

[AgentLoop](../src/agent/agent_loop.cpp) 管理一个会话。应用每轮调用一次 `Run`，传入包含历史的完整 token 序列，得到答案、更新后的序列和工作量。单轮可以不调用工具，也可以串行调用多个工具。最后调用 `Close`。原来的 `generate` 和 `e52_toolwait` 仍可分别测试文本生成和固定等待窗口。

## 框架分工

- [工具注册表和会话接口](../src/agent/agent_loop.h)由应用注册名称、说明、必填参数及回调。同一份注册表提供模型可见的调用格式、采样语法和派发前的参数检查。当前字段支持布尔值、最多 4096 字节的字符串、范围为 −9999 到 9999 的整数。每个动作只接受一个 JSON 对象。未知工具、多余或缺失字段、重复键、越界值、参数类型错误均在执行前拒绝。
- [llama.cpp 接口](../src/backends/llama_cpp/agent_codec.h)以词表模式读取同一份 GGUF，使用模型聊天模板，无法渲染时回退 ChatML。模板边界与用户、工具内容分开编码，内容禁用特殊 token 解析。每个动作通过原生 GBNF 约束和 greedy 采样器生成。工具结果序列化为 JSON 加上 `Result` 和 `Action` 分隔文本。当前协议适合这个演示，尚未实现通用 OpenAI tool-calling API。
- [运行时](../src/runtime/engine.cpp)和 [KvManager](../src/runtime/kv_manager.cpp)持有唯一的 KV 提交权。模型计算沿用已有 llama.cpp Ouro 分轮图、ggml 图缓存和设备后端。当前桥接直接管理外部 FP16 平面，llama.cpp 序列表无法表达同一位置的多轮深度、提交版本和补齐依赖。前缀匹配在 KvManager 内完成，未启动 llama-server，也未另建一份 llama_context KV。

## 一次调用如何执行

1. 在会话边界撤销尚未提交的补齐，等待已提交工作完成。只保留 token ID 逐个相同且各轮原生精确的连续前缀。重写历史时丢弃后缀，并切换前缀代际。完全相同的提示至少重算末个输入以取得 logits。上轮最后选出的 token 可能尚无 KV，下一轮会正常补入。
2. **Method 1** 在预测动作类型、工具名和整个参数对象之前就要求 Full R4，避免一个 BPE token 同时跨过分隔符和关键值。即使关闭一般的阶段先验，这个保护仍有效。确定进入 `final` 的字符串后，联合策略可选择 Chunk 起始深度，再按当前 token 的置信度早退或原地续跑。保护覆盖工具字段，无法保证模型选对业务参数。
3. 完整动作通过白名单和参数校验后，先为返回值预留上下文。最后一个工具动作 token 已由全深度选定，回送它时无需再预测参数，允许形成深轮 KV 债务。以会话、轮号和调用序号标识一次派发。回调在独立线程运行，等待期间暂停生成。
4. **Method 3** 在回调运行时由协调线程推进调度，处理资源观测、预计剩余窗口和设备准入。预测窗口只用于规划。真实返回立即结束等待，撤销过期的排队任务。CLI 演示中的算术回调没有人为延时。CUDA 的两条队列共用一张卡。
5. **Method 2** 在工具返回后检查原生 Strict 历史，若有缺口就按因果顺序追赶。有效 checkpoint 可以续跑，失效时重放已提交的输入。重放不会推进采样器或重新调用工具。正常路径只对新结果做全深度 Prefill，然后继续选择工具或作答。关闭前缀复用时，完整历史按已知 token 重建。
6. 每次动作和每轮调用都有预算。失败、取消或超时会终止该会话，不会自动重试工具。超时为协作式，回调必须检查停止标志并设置自身 I/O 超时，框架会等待工作线程退出。进程重启后的副作用去重需要应用持久化调用记录。同一会话同时最多一个在途工具。

**纯函数缓存**　只有工具注册时明确设置 `ToolSpec::pure=true` 且本轮允许复用结果，才会按工具名和校验后的参数缓存返回值。缓存限本轮，单个序列化值最多 64 KiB。命中时仍占用模型请求次数并预填结果，跳过工具派发和等待窗口。默认注册的工具每次都执行。依赖时钟、外部状态、调用身份或有副作用的工具必须保持默认设置。CLI 为加法和乘法开启缓存，可用 `--tool-cache 0` 独立关闭。日志中 `calls` 统计模型请求，`executions` 统计实际执行，`tool_cache_hits` 统计命中。

## 复现与对照

[动态早退、多行合批与跨轮复用的 4090 对照](CUDA_AGENT_PACKING.md)使用同一个 AgentLoop。应用已知下一轮需要精确历史时，可以设置 `AgentOptions::retain_for_next_turn`。CLI 的 `--agent-handoff 1` 仅作用于还有后续请求的轮次，要求启用前缀复用。当前回答不会读取下一轮问题内容。若使用前瞻合批，需要允许最终回答的可选 KV 目标达到 R4。未启用该选项时，保留精确前缀，下一轮原生 Prefill 会重算尚未补齐的后缀。

输入 JSON 顶层可设置 `"answer_style": "free"`，允许在最终字符串内生成说明。默认 `"number"` 仍提示模型只输出数字。两种风格使用相同的工具语法、参数检查和调用预算。

在授权的 flint-1058 隔离目录中，使用已经验证的 CUDA 构建记录，结果标签必须未使用。驱动校验模型和二进制摘要，持有源码读锁与 GPU 独占锁，检查显存占用、利用率和温度。

```sh
python3 -B tools/run_cuda_accuracy_suite.py --suite agent \
  --build-label cuda-build-c778000 --label agent-recheck-c778000
```

Android 和 CUDA 共用 [设备 CLI](../tools/heteroloop_android_cli.cpp)。驱动统一使用 `--mode agent --capacity 512 --max-new-tokens 96`，后一个参数是每个动作的上限。常规 CLI 默认 32。输入为包含 1 至 32 个用户回合的 JSON，`min_calls` 默认 0，`max_calls` 默认 4，上限 32。C++ 回调默认限时 30 秒，结果最多 128 个 token，预算包含结果分隔文本。CLI 只注册本地整数加法和乘法。嵌入应用可以注册其他回调，并自行提供提示模板、结果格式和取消检查。

例如，下面的输入允许模型第一轮调用零至三个工具，第二轮最多调用两个。若要强制每轮至少调用一次，可以给各轮加上 `"min_calls": 1`。最大次数只是上限，模型可以在之前选择结束。

```json
{
  "turns": [
    {"user": "Compute (7 + 5) times 3. Use tools for arithmetic. Return the number.", "max_calls": 3},
    {"user": "Add 4 to the previous answer. Use tools for arithmetic. Return the number.", "max_calls": 2}
  ]
}
```

协议允许输出形如 `{"tool":"add","args":{"a":7,"b":5}}` 的请求，或形如 `{"final":"36"}` 的最终答案。可在 [run_agent](../tools/heteroloop_android_cli.cpp) 查看注册、拆分会话和结果编码。应用持有工具与权限边界。回调只处理已校验的参数，禁止从该线程调用运行时的协调接口。

| 路径 | 输入与策略 | 用途 |
| --- | --- | --- |
| agent-full | [固定次数](../prompts/agent_math.json)，`--ablation B0 --config configs/demo_b0.json` | 主对照。全深度、热前缀、图缓存和增量同步 |
| agent-cold | 同上，附加 `--prefix-reuse 0` | 单独消融历史复用，工具不会重执行 |
| agent-joint | 同一输入，`--experiment custom --config configs/token_adaptive.json --token-exit-config experiments/token_exit/joint_chunk.json` | 联合决策，复用与主对照相同的优化 |
| agent-auto | [自由调用](../prompts/agent_math_auto.json)，B0 | 每轮最低 0 次，各轮上限为 3、2。检查模型自行选择和停止的行为 |
| e1-primary | 独立的三种 R4 切分 | 检查同后端 FP16 KV 和探针 logits 的逐位一致性 |

两条热路径都复用进程内模型、图和历史。Agent 每个只读 KV 快照行由位置、轮次、版本共同标识，首次复制时计入物理账本，版本失效或内存紧张时可释放缓存持有的引用。在途图仍持有旧版本直到完成。HTP 和 CUDA 私有平面还核验所属管理器、前缀代际、设备代际及版本。只承认已完成同步的前缀，图写入目标在执行前失效。Android OpenCL 仍走单独的传输路径。

`agent_sample.selected_id` 是语法约束后实际选出的 token，`token_output_commit.next_token` 是运行时对未约束 logits 的原始 argmax。核对动作时应以前者为准。`agent_prefill` 记录各次已复用和重新计算的位置数。各次复用量可以包含同一段历史，不能解读为唯一 token 数。`agent_tool.wait_ms` 为协调线程从派发到观察到完成的时间，包含线程和调度开销。`agent_tool.strict_ms` 单列检查及追赶时间。`agent_turn.wall_ms` 从进入执行循环起计，包括本轮预填、工具和生成，不含加载模型。演示 JSONL 会记录 token ID、算术参数及答案，应用接入敏感数据前应按需脱敏。

## 云端实测

[检查记录](AGENT_LOOP_CHECKS.json)对应代码 `c778000`，模型为 Ouro-1.4B Q4_0，CUDA 在 flint-1058 的一张 RTX 4090 上运行。原始事件和控制台日志位于云端隔离目录的 `results/agent-c778000/<路径>/`，其中每个路径名取自下表或 `e1-primary`。计时为单次运行的两轮 `agent_turn.wall_ms` 之和。固定次数用例要求第一轮两次、第二轮一次，用户文本也提示了运算顺序。模型实际生成参数，工具实际计算，结果没有预置。

| 路径 | 请求数 / 执行数 | 实际 Prefill | 累计复用位置 | 两轮耗时 | 模型答案 |
| --- | ---: | ---: | ---: | ---: | --- |
| agent-full | 3 / 3 | 221 | 872 | 7267.21 ms | 36、40 |
| agent-cold | 3 / 3 | 1093 | 0 | 28368.55 ms | 36、40 |
| agent-joint | 3 / 3 | 224 | 869 | 7746.55 ms | 36、40 |
| agent-auto | 4 / 4 | 232 | 1155 | 8291.86 ms | 108、112，任务失败 |

**对照与归因**

- 三个固定次数路径均依次执行 `add(7,5) → 12`、`mul(12,3) → 36` 和 `add(36,4) → 40`，全部 62 个约束采样 ID 一致。热前缀让 Full R4 少预填 872 个位置，减少 79.78%。三次工具返回各自仅追加 10 个 token。该差值属于常规前缀复用。
- 联合路径 56 个受保护预测全部使用 R4，另 6 个采样预测在 R2 退出。另有一次回送工具结束符时从 R2 原地续跑到 R3，该步骤未采样新的动作。三个工具返回都完成了原生精确补齐。工具等待为 0.3559 至 0.5371 ms，Strict 检查和等待为 4.8427 至 9.2052 ms，不能据此认定真实工具时延掩盖了补齐。
- 第二轮联合路径保留 218 个原生位置，全深度保留 221 个。联合路径多预填 3 个位置。联合路径前台 1119 轮、后台主队列 5 轮，合计 1124 轮，与全深度热前缀相同。此次联合路径耗时更长。后续性能比较应固定提示和工具条件，优先对照热前缀 Full R4。
- 自由调用允许直接结束。模型前两步正确得到 12、36，随后追加 `mul(36,3) → 108`，第二轮执行 `add(108,4) → 112`。参数合法，动作语义错误。仅靠 R4 和类型检查无法判断任务何时完成。同一问题的早期版本也已保留在检查记录中。带数值示例的 `8ba02a0` 两次输出 5，未展示工具签名的 `7c854e8` 零次调用并输出 21、25。不能据此单独归因于某一项改动。驱动中的 `status` 记录执行协议和运行时不变量，`answers_exact` 单独记录答案是否等于 36、40。

云端 CTest 141/141 通过，10 项 Agent 用例各再连续通过 20 次。独立 E1 的 1+3、2+2、3+1 三种切分在 CUDA 主队列上均通过 FP16 KV 和 FP32 探针 logits 逐位比较。flint-1063 完成 arm64-v8a CLI、运行库、回放程序和 HTP v81 交叉编译。本轮未操作手机，未在 Windows 运行实验。

## 验证范围

上面的历史记录使用逐位置 Prefill。后续已接入[批量 Prefill 和 llama.cpp 原生吞吐对照](CUDA_THROUGHPUT.md)以及[设备驻留 KV](NATIVE_KV.md)。CUDA Agent CLI 默认批量上限为 128，传入 `--prefill-batch 1` 可逐位置运行。Android 可选 1、2 或 4，默认 1。原生双序列试验独立运行，多会话自适应补齐与跨请求共享仍待实现。单个算术任务不足以证明 SOTA、质量相当、异构加速或工具等待收益。
