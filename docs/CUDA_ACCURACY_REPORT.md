# CUDA 后端与统一 KV 精度验证

2026-12-11，Asia/Shanghai。代码受测版本 `8c214a29fbee852b612de8e7da9de00759549a47`。在获授权的 `flint-1058` RTX 4090 上完成 **10/10 项真实模型 smoke**；Windows 与 Linux 各 **75/75 CTests** 通过，Android NDK 交叉编译通过。本轮没有运行手机上的新版程序。

机器可读结果见 [CUDA_ACCURACY_SUMMARY.json](CUDA_ACCURACY_SUMMARY.json)，完整构建记录、JSONL、console、GPU 采样和清理记录见 [CUDA_ACCURACY_EVIDENCE.tar.gz](CUDA_ACCURACY_EVIDENCE.tar.gz)。所有结果保留 `simulation=false / acceptance_signed=false`；测量完成不等于论文任务精度验收。

## 共享执行合同

Android 与 CUDA CLI 编译同一份实验驱动，复用 `HeteroLoopRuntime → KvManager → owner/worker → llama_hl_run`。恢复计划、不可变 snapshot、checkpoint 版本检查、因果闭包、Strict 屏障、取消和 fence 后发布相同。两端共用 `OwnedLlamaState` 的模型加载、FP16 平面、导入和 workspace 对账。

CUDA foreground/recovery 都绑定同一张 GPU，分别拥有 backend handle、权重、私有 KV 和图缓存；通过 CPU FP16 staging 同步权威 KV。它验证同设备异步恢复逻辑，不证明手机异构性能。手机域为 HEXAGON，桌面域为 CUDA；跨域提交拒绝。CUDA secondary 可以产生本域 native reference；手机未标定的 OpenCL 结果仍不允许进入原生 Strict。

新增两种共享精度入口：

- `--mode accuracy`：固定 teacher-forced 历史，比较 candidate 与同 GGUF Full R4 的 logits、KL、NLL/PPL、top1 及 gold token accuracy。
- `--accuracy-kind repaired_prefix`：浅轮处理 prompt 前缀，真实 Tool-Wait 异步补齐并过 Strict，再用相同的最后一枚 prompt 做 R4 probe。比较完整前缀 KV 和第一枚 completion 的分布。probe 不发布新 token/KV，也不推进 Agent 输出。

## 环境、构建与隔离

- 仅用 GPU 物理编号 **2**，UUID `GPU-5230ed6b-99d1-5f7f-b746-707c95ab50ce`；`CUDA_VISIBLE_DEVICES` 固定此 UUID，CLI 逻辑设备为 0。GPU 0/1 未用于构建测试或推理。
- 新建源码、SDK、构建、运行及缓存保留在 `/home/yuanyiyan/heteroloop_cuda_accuracy/`；安装了私有 CUDA **12.8.93**、GCC **13.4.0**、CMake **3.31.11**、Ninja **1.12.1**。驱动 **580.159.03**，SM 架构 **89**。63 个工具链包下载后逐个核对 SHA256。
- 独立 llama.cpp 源码副本，原始参考未修改。模型独立复制，大小 **835,411,744 B**，SHA256 `00eecef2dab71d8363fd627bd56dd34d61142eab94f233b45e5a054a2b52ed3a`，与手机使用的 GGUF 相同。
- 源归档 SHA256 `5bf470280607abc88b6bb5cfd47a51b2da85757a11552c2f4e5cf5d4e5eeba4f`；CUDA CLI SHA256 `c611bf857fa23ae6febab8f071c6c184bcbb3200085009a335608288c929469e`。
- CUDA preset：`HETEROLOOP_CUDA=ON`、`GGML_CUDA=ON`、`HETEROLOOP_LLAMA=ON`、Release/shared libs，Hexagon/OpenCL 关闭。构建脚本显式指定私有编译器及 Conda `targets/x86_64-linux` 布局；精确命令保存在 build.json。最终增量 configure/build/CTest 共 **33.748 s**；之前已编译的 CUDA 算子缓存被复用，这不是首次完整构建耗时。
- Android 在 `flint-1063:/home/yuanyiyan/heteroloop_v1_build/` 使用原 NDK r27c、已授权 Hexagon SDK 子目录和目标 OpenCL 重新构建 `heteroloop / heteroloop_replay / heteroloop_android_cli / htp-v81`，**25.907 s** 通过。Android CLI SHA256 `86c659e39597502166ba9e180f6d27ec20a5d5ed972fa06a7d21dc09861e370a`。
- 两台主机源构建锁互斥；CUDA 整套运行持有 GPU UUID 专用 advisory lock，并固定输入哈希。启动前要求显存 <=64 MiB、利用率 0、温度 <=55°C；运行中每 2 s 采样，超过 75°C 或超时仅停止自己启动的进程。没有终止外来进程。

## 实测结果（capacity=512）

| 项目 | 实际结果 |
|---|---|
| E1 primary | 1+3 / 2+2 / 3+1 各比较 1,572,864 个 FP16 元素，全部逐位一致；新 R4 probe 的 FP32 logits 逐位一致 |
| E1 secondary | 同上，补齐实际经过后台 worker 和 KvManager 发布；三个 split 均逐位一致 |
| Full R4 文本自对照 | 3 条样本、5 个 completion token；logits max-abs/RMSE/KL 均 0，top1 agreement=1 |
| R2 直接输出 | max-abs **6.094194**、RMSE **0.933351**、平均 KL **0.307474**；NLL R4 **0.816151** / R2 **1.312498**，PPL **2.261778 / 3.715443**；本小样本 top1 agreement=1、双方 gold token accuracy=0.8 |
| R2 前缀补齐后 R4 probe | 3 条样本，前缀长度 1/4/4；393,216 / 1,572,864 / 1,572,864 个 FP16 元素全相同，错字数 0；logits max-abs/RMSE/KL 全 0，top1 agreement=1，双方 NLL **0.808873** |
| 真实后台恢复 | 上述 repaired-prefix 运行记录 **9 次** secondary native 提交；观察到的恢复 batch 都为 **1** |
| adaptive 入口 | 导出了真实 R1 entropy/margin；14 条有数值记录，gate 缺失、未校准，实际均保持 R4。不能据此声称自适应浅轮已通过质量标定 |
| Tool-Wait 400 ms | 窗口实测 **400.055 ms**，Strict 前缀 **2→4**，返回到读屏障 **0.053 ms**，到首次输出 **16.785 ms**；CLI 工作区间 **548.998 ms** |
| 自由生成 | 原始 4-token prompt，真实自回归输出 8 token，max_new_tokens 终止；含 prompt 的工作区间 **369.968 ms**，无外部工具执行 |

精度样本是 `prompts/accuracy_smoke.jsonl`，仅 greeting/arithmetic/geography 三条。prompt 使用 special/BOS，completion 单独编码且不加 special。repaired-prefix 只评分每条的第一枚 completion（共 3 token），不能与普通 completion 的 5-token PPL直接混用，也不是 Agent 成功率或任务 EM。

## 实测发现并修复的精度错误

旧 `HiddenStatePool` 把 bridge 导出的 FP32 hidden 隐式压成 FP16。独立 E1 直接传原始 FP32 hidden，因此旧 E1 通过不能覆盖运行时 checkpoint 这一跳。新增 repaired-prefix 入口在 `c160ecb` 暴露：前缀 KV max-abs 最高 **0.297852**，后续 R4 logits max-abs **0.206894**、平均 KL **0.000390201**；进程 exit 0 当时仅表示测量完成。

`8c214a2` 改为 FP32 checkpoint，默认槽从 4096 B 变为 **8192 B**，payload 总池仍 **64 MiB**；2048 个位置需要 16 MiB payload。租约代际、in-flight/fenced/free 与内存上限不变。新增不可被 FP16 精确表示的浮点数回读回归；同模型、同数据、同配置重跑后，上表 repaired-prefix 的 KV 与 logits 误差全归零。修复同样进入 Android 交叉构建，手机实际运行仍待恢复连接后验证。

构建阶段还修复了 Conda CUDA 头文件查找和私有 cache 路径，以及参考 fork 不受 `LLAMA_BUILD_EXAMPLES` 控制的外部 example 目标。部署打包脚本曾误排除 `src/models`，已重新生成完整独立源码归档，并在 builder 加入必需模型源文件检查。所有失败构建记录保留在证据包中。

## 基线速率的含义

两组各 2 token warmup、8 token 测量，分别交换运行先后次序。reference 为 **same_bridge_full_r4**，并非独立 `llama_context` 或 HF 实现。

| 顺序 | direct reference 端到端 tok/s | Runtime B0 端到端 tok/s | Runtime B0 图计算 tok/s |
|---|---:|---:|---:|
| reference → runtime | 42.464 | 42.914 | 158.987 |
| runtime → reference | 34.640 | 42.685 | 158.978 |

两组 sampled IDs 相同，Runtime B0 图计算中位数约 **6.29 ms/token**；runtime/reference 图总时长比例 **0.986483 / 0.999507**。受测路径没有出现明显的图计算退化。CPU snapshot 导入、逐层 KV 回读、资源查询和调度使端到端速率明显低于 graph-only；短样本仍有 CPU/传输波动，不能据此给出吞吐加速比或宣称达到标准 CUDA 引擎的最优速率。

## 资源、清理与复现

最终套件 23:41:48–23:42:49 CST；最终清理证明采于 **23:43:25 CST**。起始 GPU **34°C / 1 MiB / 0%**，2 s 采样峰值 **36°C / 2848 MiB**；清理 **33°C / 1 MiB / 0%**。采样峰值不是连续硬件峰值。host 账本峰值 **455.5 MiB**，VRAM 保守账本峰值 **4337.140 MiB**（包括加载/driver/workspace envelope），这些预算值不能冒充实际 RSS/PSS 或精确驱动驻留。

最终本程序 PID 列表为空；UUID lock 内容为空，device/source 锁均可非阻塞重新获取，选定 GPU 的可见 compute-process 查询为空。该进程视图与 advisory lock 无法约束其他命名空间的独立客户端。源码、工具链、模型、缓存、二进制与日志留在独立目录供复现，没有清除其他工作区。

在该主机独立目录中可重新运行（label 必须唯一）：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/run_cuda_accuracy_suite.py \
  --build-label cuda-build-8c214a2 --label cuda-repeat-001
```

一般平台构建和自备数据运行命令见 [CUDA_ACCURACY.md](CUDA_ACCURACY.md)。CUDA profile 仍是明确标注的归一化占位成本，未完成性能调度标定。当前结果仅覆盖这一模型、Q4_0/FP16 KV、短前缀及所观察到的 B=1 图；不覆盖长上下文、其他 batch、手机跨后端、DMA-BUF 大前缀、前台干扰或完整 Agent 评测。
