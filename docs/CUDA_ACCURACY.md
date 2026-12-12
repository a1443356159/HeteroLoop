# CUDA 桌面精度实验

使用 [`--suite consumer` 功能验收](KV_CONSUMER_RUNTIME.md) 检查消费者请求、轮次与等待预算、Strict 重建、自由生成和多轮工具调用。

单 token 当前轮置信度早退/续跑入口见 [TOKEN_DYNAMIC_EXIT.md](TOKEN_DYNAMIC_EXIT.md)。它复用本实验驱动，Chunk 策略暂不参与；下面的旧版 10 项硬件报告保留原受测版本，不能代替新版逐轮路径的验证。

本入口复用手机的 `HeteroLoopRuntime`、`KvManager`、`HtpOwner`、`AdrenoWorker`、补齐计划、读屏障、取消和版本校验。两个可执行文件编译**同一份** `tools/heteroloop_android_cli.cpp`；差异只在平台工厂、资源探针和后端能力。真实 4090 结果、checkpoint 精度修复和适用边界见 [CUDA_ACCURACY_REPORT.md](CUDA_ACCURACY_REPORT.md)；编译或 Host mock 通过不代表 CUDA 实测通过。

## 同一张 GPU 上如何补齐

CUDA 工厂把 foreground/reference 和 recovery 两种角色都绑定到显式选择的一张 NVIDIA GPU。每种角色拥有独立 ggml CUDA backend handle、权重实例、图缓存和私有 FP16 KV 平面，仍由两条线程提交。后台结果先经过设备 fence，再交给唯一 reference owner，通过同一个 `KvManager::Commit` 发布到 CPU 权威 KV；下次读取仍导入不可变的版本化 snapshot。

这是**同 GPU、同 CUDA 实现的两条逻辑通道**，不伪装成 HTP+Adreno。实际 CUDA stream、传输和计算可能争用或串行化，因此不据此证明手机异构加速、Tool-Wait 收益或能耗改善。当前通过 CPU FP16 staging 同步，不实现 CUDA P2P、共享权重或零拷贝权威 KV。

`OwnedLlamaState` 是两端共用的模型装载、geometry 校验、FP16 平面分配、snapshot 导入、workspace 账本、fence 与 teardown 实现；`MakeLlamaDeviceHooks` 和 `llama_hl_run` 也是同一份代码。手机的 DMA-BUF 扩展保留在 SM8850 工厂中，CUDA 不调用或伪造该能力。

Hidden checkpoint 保留 bridge 导出的 FP32 值，默认每槽 8192 B（2048 float）；payload 池仍为 64 MiB。FP16 指 KV 平面精度，不代表可把恢复输入也无损降为 FP16。旧池的隐式 FP16 压缩曾在此次 CUDA 运行时精度检查中产生误差，已移除；手机也使用同一修复。

## 数值来源与 Strict

每个 KV 会话冻结 `ReferenceDomain`：手机为 `HEXAGON`，CUDA 为 `CUDA`。`NumericClass::REFERENCE` 的含义是**当前会话参考实现产生的结果**，不是跨设备位级相同。旧枚举名 `HTP_REFERENCE` 保留为源代码兼容别名。

- backend、snapshot 和提交结果的 reference domain 必须匹配。跨域提交被拒绝，不会把 CUDA 结果写进 Hexagon 会话。
- CUDA 的两个角色使用同一实现、模型与精度配置，产出本域 native reference KV。因果闭包仍由 `KvManager` 根据真实依赖推导，不信任 backend 自报的 exact 标志。
- SM8850 的 Adreno 结果仍为 `CROSS_BACKEND_FP16`，其祖先标记仍传播；现有 GPU Strict 校准开关仍被手机工厂禁止。新增 CUDA 能力没有放宽手机合同。
- 调度器读取不可变的 `secondary_reference` 后端能力，允许 CUDA recovery 承担本域 Strict 补齐；手机跨后端 Strict 继续走 Hexagon。Strict 的因果合同与实际数值误差是两项检查，需运行 E1/精度评测，不因标记为 native 就自动签署精度验收。

`htp_only/gpu_only`、`HTP_REPAIR/GPU_BACKFILL` 和两个 worker 的类名是兼容旧 API 的角色名。在 CUDA 中分别表示 foreground/recovery 队列，二者都在 GPU 执行。

## 构建

需要独立且已应用当前 patch 的 llama.cpp checkout、CUDA Toolkit、支持的 C++ 编译器、CMake 和 Ninja。源码与权重不会在配置阶段自动下载。Linux 命令如下；Windows CUDA 构建需要 NVCC 支持的 MSVC 环境，Host 的 MinGW 测试不等于 Windows CUDA 构建验证。

```sh
export LLAMA_CPP_DIR="$PWD/third_party/llama.cpp"
export CUDA_CACHE_PATH="$PWD/.cuda_cache"
mkdir -p "$CUDA_CACHE_PATH"
cmake --preset cuda-accuracy -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build --preset cuda-accuracy --parallel 6 --target heteroloop_cuda_cli
```

`HETEROLOOP_CUDA=ON` 打开共享 llama bridge 和 `ggml-cuda`。CUDA preset 关闭 Hexagon/OpenCL，使用当前 Ouro 架构与连续 FP16 KV 布局，capacity 为 32 的倍数且 <=2048。

Conda 的 CUDA 多目标布局可能把头文件放在 `$CONDA_PREFIX/targets/x86_64-linux/include`；此时还需 `-DCUDAToolkit_TARGET_DIR=$CONDA_PREFIX/targets/x86_64-linux`。隔离主机的 `build_cuda_accuracy_remote.py` 已显式处理该布局，所有编译临时文件和 CUDA cache 也保留在该工作目录内。

运行前必须显式设置 `CUDA_VISIBLE_DEVICES` 为获授权 GPU 的 UUID；未设置时 CLI 拒绝执行。`--cuda-device` 选择屏蔽后的逻辑编号，单 GPU mask 时使用 0。CUDA 工厂不会自动寻找另一张卡作为 recovery。

## 逐层 KV 与修复后输出检查

```sh
./build/cuda-accuracy/heteroloop_cuda_cli \
  --model models/ouro-q4.gguf --capacity 512 --prompt-file prompts/smoke.txt \
  --mode e1_equiv --ablation B0 --e1-recovery-lane primary --output e1-primary.jsonl

./build/cuda-accuracy/heteroloop_cuda_cli \
  --model models/ouro-q4.gguf --capacity 512 --prompt-file prompts/smoke.txt \
  --mode e1_equiv --ablation B0 --e1-recovery-lane secondary --output e1-secondary.jsonl
```

两条命令分别比较 Full R4 与 1+3 / 2+2 / 3+1：第一条在 foreground 完成切分补齐，第二条把补齐交给 recovery worker，并通过真实异步完成队列和 `KvManager` 提交。当前 E1 是 batch=1 的固定历史诊断。

JSONL 保存每 token/round/layer 的 FP16 哈希和直接位级比较。容量有余量时，还在修复后的完整前缀上执行同一个新 R4 token，比较其 FP32 logits 字节、最大绝对误差、RMSE 与 top1；该 probe 不计入前缀 KV 比较字数。满容量时明确记录 `probe_checked=false`。任一 KV 或 probe 位级不一致返回 exit 2，保留误差数据，不自动放宽容差。

## 文本条件精度

输入是 UTF-8 JSONL，每条记录恰好包含：

```json
{"id":"example-1","prompt":"The capital of France is","completion":" Paris."}
```

`prompts/accuracy_smoke.jsonl` 仅供接口 smoke，不是论文评测集。最多读取 `--max-examples` 条，默认 128；记录 ID 必须唯一，文本非空。

```sh
# 同模型 Full R4 自对照，预期误差为 0；实际以 JSONL 为准。
./build/cuda-accuracy/heteroloop_cuda_cli --model models/ouro-q4.gguf --capacity 512 \
  --mode accuracy --dataset-file prompts/accuracy_smoke.jsonl --max-examples 3 \
  --experiment custom --config configs/cuda_accuracy_r4.json --output accuracy-r4.jsonl

# 测量 R2 输出及真实异步补齐策略下的差异。
./build/cuda-accuracy/heteroloop_cuda_cli --model models/ouro-q4.gguf --capacity 512 \
  --mode accuracy --dataset-file prompts/accuracy_smoke.jsonl --max-examples 3 \
  --experiment custom --config configs/cuda_accuracy_r2_async.json --output accuracy-r2.jsonl
```

每条样本顺序运行 reference Full R4 与 candidate；两者使用完全相同的 teacher-forced 输入 token 历史。prompt 使用 special/BOS，completion 单独编码且不添加 special，JSONL 明示此分词合同。第一枚 completion 的分布取自最后一枚 prompt 的 logits；此后喂入金标准 continuation token，避免把生成轨迹分叉误算为同位置数值误差。

输出包括每 token、每样本和总计的 logits max-abs/RMSE、KL(reference||candidate)、top1 一致率、对金标准的 token accuracy、条件 NLL 和 perplexity。reference logits 的 CPU 留存也记入 host 账本。任务精度不由进程 exit 0 判定：R2 有误差也是成功完成的测量。

`--accuracy-kind repaired_prefix` 专门检查真实异步补齐后的输出：先按 candidate 策略喂入除最后一枚以外的 prompt，进入 Tool-Wait（默认 400 ms），返回后通过 Strict 屏障，再以相同的最后一枚 prompt 执行 R4 probe。reference 从原生 Full R4 前缀执行相同 probe。此模式每样本只评分第一枚 completion，同时比较完整前缀 FP16 KV 的位级差异、max-abs 和 RMSE；不把剩余 completion 算入样本数。

```sh
./build/cuda-accuracy/heteroloop_cuda_cli --model models/ouro-q4.gguf --capacity 512 \
  --mode accuracy --dataset-file prompts/accuracy_smoke.jsonl --max-examples 3 \
  --accuracy-kind repaired_prefix --tool-window-ms 400 --experiment custom \
  --config configs/cuda_accuracy_r2_async.json --output accuracy-repaired-prefix.jsonl
```

`HeteroLoopRuntime::ProbeReference` 复用 owner、准入和 `KvManager::AcquireRead`，强制本域 Strict，不接受近似前缀。计算后取消 publication ticket，保留不可变 snapshot 用于比较，不增加会话 token、commit 序号或 Agent 输出。手机和 CUDA 都使用这个入口；未在窗口内完成的补齐仍由原有 Strict catch-up 处理。

这是条件 next-token 精度，**不是自由生成任务 EM、工具调用成功率或 Agent 质量**；现有 `generate` 模式可另行收集真实生成文本。Full R4 和 candidate 共用同一份 GGUF，当前入口不自动把 Q4_0 与另一个 FP16 权重文件混合比较。自适应路由的未标定 guard 仍保守，不伪造 calibrated 特征。

手机使用同一条 `--mode accuracy --dataset-file ...` 路径；由 `plk110_bringup.py` 锁定、检查进程和温度后启动，不能绕过手机准入。比较两平台时还需固定模型/词表 SHA256、数据、effective policy、实际输出深度和实际历史长度。

## 调度、资源与结果边界

新增 `--suite kv` 覆盖 R2→R3→R4 后台恢复、三组历史缺口策略和不同源深度的 KV 失效对照。详见 [设计与实验入口](KV_RECOVERY_DESIGN.md) 及 [观测结果](KV_RECOVERY_REPORT.md)。`--accuracy-kind kv_invalidation` 只允许 CUDA 上的独立诊断实例，实验中的失效 KV 不能进入正常生成或通过 Strict。

`profiles/cuda_accuracy.json` 是明确标记的**未实测、归一化调度成本输入**，只为运行控制逻辑提供完整字段，不能用其中数字报告 CUDA 速率。真实 graph/backend/admission/wall 时间从实际执行记录；研究性能调度前必须另行采集匹配 shape 的 CUDA profile。

`configs/cuda_accuracy_r2_async.json` 把可选补齐限制在 recovery 队列，`cuda_accuracy_r2_primary.json` 限制在 foreground 队列，可比较同 GPU 两种逻辑调度。手机的同名配置仍受后端能力约束，不允许其绕过未标定的 GPU Strict。

CUDA 的 host RAM 和离散 VRAM 使用独立物理账本，不把显存当成 MemAvailable。host floor 至少 1536 MiB；VRAM floor 默认至少 512 MiB，可通过 `--cuda-vram-floor-mib` 提高。每图读取真实 host/VRAM 可用量，未知或不足拒绝执行。模型、私有 KV、workspace 与 driver envelope 都在 VRAM 账本中；CPU KV、hidden 和 snapshot 位于 host 账本。

桌面没有 Android HAL/NSP/前台探针时记录 unknown，QoS 保守运行，不伪造手机温度或帧率。手机的强制 `DeviceAdmission`、温度迟滞和硬阈值保持生效。所有设备结果仍为 `simulation=false / acceptance_signed=false`；任何 mock、语法检查、CUDA 同后端结果都不能替代 PLK110 的跨后端数值、DMA-BUF、温度、前台干扰或性能验证。
