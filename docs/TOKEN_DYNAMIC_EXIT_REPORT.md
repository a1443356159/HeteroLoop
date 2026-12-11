# 单 token 动态早退、checkpoint 重建与系统测试

2026-12-12。最终运行时代码 `e72496d0f59bbf5b3cf815d2a6b1e81d653061e7`、测试驱动 `2bbd9c4` 已完成 **Windows/Linux 各 83/83 CTests、真实 Android 交叉构建，以及 RTX 4090 的 13 项执行/精度检查和 6 项系统检查，全部通过**。PJZ110 仅做只读预检，未运行模型。

下方数值表保留首轮 `ae75210` / 驱动 `0a6911e` 在 GPU 2 上的观测；末节记录最终版本在 GPU 0 上的完整复验。机器可读 SUMMARY 顶层为最终结果，`initial_validation` 为首轮数据；证据包分 `initial/` 和 `final/`。

[机器可读结果](TOKEN_DYNAMIC_EXIT_SUMMARY.json) · [运行日志与散列清单](TOKEN_DYNAMIC_EXIT_EVIDENCE.tar.gz) · [接口与使用方法](TOKEN_DYNAMIC_EXIT.md)

手机预检证据保留必要型号/SoC和命中进程，未纳入无关系统属性及其他应用进程列表；推理 JSONL/console、温度和内存记录保持完整。

## 已实现的执行行为

- opt-in 的 `--token-exit-config` 路径在**当前 token 的当前候选轮**读取 entropy/margin、可用 gate、hidden 相对变化等信号；不安全时从 FP32 hidden 继续执行下一轮，不重做 embedding。
- 中间结果保持私有。最终累积 R1…Rd KV 一次 Commit，之后才返回采样结果、登记 debt；同一 session/position 只发布一次。
- KvManager 延长事务时原子校验旧票据、输入和历史版本；下一轮历史不满足或版本变化则取消未发布结果，原生 Strict 追赶后重试。未让 logits 守卫冒充近似 KV 的质量标定。
- 混合深度 checkpoint 失效、丢失或不兼容时，后台可重放固定已提交 token 重建状态，不再只重复尝试旧 checkpoint。成功原生恢复后回收原 checkpoint；无 hidden 的重放由冻结 token/snapshot 保持生命周期。
- 幂等缓存缩为精简回执，不再为每一步保留全量 GraphRequest/snapshot/read-set/hidden。

Chunk router 与这条 token-local 路径明确分开。未指定新配置时保留旧路径，固定 R1–R4 和 B0–B5 继续作为诊断基线。

## 真实模型动态深度与精度

首轮设备为 `flint-1058` 物理 GPU 2：RTX 4090，UUID `GPU-5230ed6b-99d1-5f7f-b746-707c95ab50ce`。foreground 与 recovery 都在此 GPU，使用相同 Ouro-1.4B Q4_0 GGUF、FP16 KV、FP32 hidden；capacity=512。权重 SHA256 与之前手机模型一致，精确输入及二进制身份记录在 SUMMARY 中。

| 检查 | 观察结果 |
|---|---|
| 强制逐轮 R1→R2→R3→R4 | 14 个输入步骤、56 段计算、14 次最终发布；5 个 completion 分数与融合 Full R4 的 logits max-abs/RMSE/KL 全为 0，top1 agreement=1 |
| 当前轮 logits 置信度早退 | 14 个输入步骤实际选择 **R2=3、R3=3、R4=8**；并非固定 R2 或永远 R4 |
| 置信度分布误差 | 5 个 completion token：max-abs **4.062163**，RMSE **0.439778**，平均 KL **0.029075**；top1 agreement=1，gold token accuracy=0.8 |
| 条件 NLL/PPL | Full R4 **0.816151 / 2.261778**；动态策略 **0.806043 / 2.239032**。仅三条 smoke 样本，不构成质量提高的统计结论 |
| 真实 hidden 特征 | 动态样本 35 段已执行候选均有 finite hidden delta；强制逐轮样本 56 段均有 finite hidden delta |
| 自由生成 | 4 个 prompt + 8 个输出 token；与此次 Full R4 的 8 个输出 ID 相同。7 个后续生成计算步骤深度为 **R2=5、R3=1、R4=1**；第一枚输出来自最后一个 prompt 步骤 |
| 动态前缀补齐后 R4 probe | 三条样本前缀长度 1/4/4；KV 共比较 393,216 / 1,572,864 / 1,572,864 个 FP16 元素，全相同；R4 probe logits、KL 误差为 0 |

默认 `gate_and_logits` 缺失必需 gate 时继续到 R4。此次可变深度来自显式的 `experimental_logits.json`（entropy<=3、margin>=0.15），**不是训练好的退出分类器或 held-out 质量标定**，所有记录 `quality_calibrated=false`。5 个 token 的条件分布分数不等于自由生成任务正确率，也没有完整 Agent 成功率结论。

## 重建、冲突与一次发布测试

新增 8 组 Host 测试覆盖信号来源/缺失、未提交的逐轮执行、Full R4 对照、前缀版本冲突后重试、取消/准入关闭、事务篡改及旧票据拒绝、混合深度重建与运行时 debt。

原 R1→R2 复现中，后台完成第一个 token 后，第二个 token 的旧 checkpoint 正确失效。修复后后台自行完成第二个 token：Strict 前缀到 **2**、pending debt 到 **0**，primary 执行数仍为原来的 **2**；secondary 执行一次 resume 和一次固定 token replay。后续 Strict 读取直接 Pass，不再引入 primary 同步追赶。

这是 Host mock 控制流复现，不冒充真实手机混合深度实验。真实 CUDA 的动态前缀、版本阻塞重试和最终数值检查则见上述 JSONL。

## 对照设计增加的系统实验

| 项目 | 结果 |
|---|---|
| B0–B5 六 arm 矩阵 | 六组均通过 Strict；B0=R4，B1–B5=固定 R2，用于恢复/调度诊断，不计为自适应质量证据 |
| 长前缀 secondary E1 | 实际 **46 token**，跨越 32-token 图缓存 bucket；1+3/2+2/3+1 各比较 **18,087,936** 个 FP16 元素，KV 和后续 probe FP32 logits 均逐位一致 |
| 0/400/1000 ms Tool-Wait | 均完成因果屏障和返回后输出；原始期望/实际窗口与等待时间保留 |
| demand-aware 与 on-demand | 同输入和策略，检查确认 effective policy **只差 timing_policy**；on-demand 不在窗口中预补齐，返回后执行追赶 |
| 动态前缀修复 | 使用真实 token-local 深度选择，再经过 Tool-Wait、恢复和 Strict probe；KV/logits 误差为 0 |

Tool-Wait 的单次观测（ms）：

| 策略/请求窗口 | 实际窗口 | Strict 前缀变化 | 返回到可读 | 返回到首次输出 |
|---|---:|---|---:|---:|
| demand / 0 | 5.892 | 2→2 | 34.056 | 48.071 |
| demand / 400 | 400.056 | 2→4 | 0.053 | 15.425 |
| demand / 1000 | 1000.056 | 2→4 | 0.053 | 16.531 |
| on-demand / 400 | 400.056 | 0→0 | 60.453 | 74.219 |

请求 0 表示无主动等待，资源采集/事件处理仍消耗约 5.892 ms，不能当作绝对零时间窗口。上述短 trace 展示窗口隐藏与按需追赶行为，不是多次随机化、排除所有混杂因素后的加速比。

## 新的性能问题：减少前台 loop 尚未变成端到端收益

动态条件分布样本的已提交深度总和为 47，但实际执行了 **50 个前台 round**：一次历史屏障导致 3 个未提交 round 作废重算。Full R4 对照为 56 round。自由生成对应 **33 个已提交 round、35 个实际前台 round**，对照为 44。以上尚未包含后台恢复工作，不能据此声称总计算量或能耗按相同比例下降。

同一 8-token 生成样本：Full R4 CLI 工作区间 **352.789 ms**，动态路径 **525.266 ms**。**这次动态路径更慢，没有实现加速。** 多次 LM head、分段提交、hidden/切片同步和屏障重试都需进一步计量与优化；没有仅按 loop 数减少就推导性能收益。

原生 B0 图计算约 **159 tok/s**，端到端 **44.445 / 44.791 tok/s**（交换顺序的两次观测），仍是同 bridge Full R4 参考，不是独立标准 llama_context/HF baseline。CUDA 调度 profile 仍是未标定的归一化成本；本轮不证明手机异构加速、前台 UX、P99 SLO 或联合调度最优。

这为后续 Chunk 方法给出具体问题：保持当前 token guard 的同时，利用历史风险局部性选择可融合的默认深度，减少不必要 head/分段和失败重算；还必须分开建模输出风险、KV 价值和真实恢复闭包成本。相关假设、文献边界及四组实验计划已记录在 [局部性研究笔记](CHUNK_LOCALITY_RESEARCH_NOTE.md)，尚未作为已证实的方法结论。

## 构建、设备状态与清理

- Windows **83/83**，9.73 s；Linux CUDA-linked Host **83/83**，16.24 s。bridge 12 个翻译单元及 2 个 Android 条件分支检查通过。
- flint-1058 私有工具链 CUDA 12.8 / GCC 13.4，架构 89；本轮增量 configure/build/CTest **33.919 s**。
- flint-1063 原隔离目录使用 NDK r27c 和已授权 Hexagon SDK 子目录，构建 `heteroloop / heteroloop_replay / heteroloop_android_cli / htp-v81`，**27.085 s** 通过；包包含三个退出配置文件。该包仍针对 PLK110/SM8850，不是 PJZ110 适配包。
- PJZ110 只读检查得到 **SM8750**。初检和末检都有 `llama-server` PID **12024**、`org.legato.citius.c2` PID **4890**，不符合空闲条件；未部署、未执行推理、未终止任何外来进程。预检在 `device-15001.lock` 下执行，退出释放。HAL 的 cached 与 current 温度分区不同，不将旧缓存高温误报为当前温度。
- GPU 实测开始 **00:24:25 CST**；最终清理 **00:30:31 CST**。起始 **30°C / 1 MiB / 0%**，2 s 采样峰值 **36°C / 2896 MiB**；清理 **30°C / 1 MiB / 0%**。没有本程序剩余 PID；可见 compute-process 查询为空，device/source 锁可非阻塞重新获取。
- 首轮使用 GPU 2；最终复验使用 GPU 0，GPU 1 未运行本任务。全部构建/运行/缓存保留在指定独立主机目录；无外来进程被终止。advisory lock 和当前进程视图不能约束其他命名空间的独立客户端。

本轮 capacity 为 512，但没有把短前缀结果宣传为满 512-token 质量/性能验证；46-token 扩展检查针对 E1，长上下文动态早退、其他 batch/模型及手机实测仍需单独覆盖。

## 复现

在 `flint-1058:/home/yuanyiyan/heteroloop_cuda_accuracy/` 使用已验证的 build record（label 必须唯一）：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/run_cuda_accuracy_suite.py \
  --build-label cuda-build-e72496d --label token-repeat-001 --gpu-uuid GPU-3fe63c80-9f4f-2642-6ba5-bb3da949e9ca

PYTHONDONTWRITEBYTECODE=1 python3 tools/run_cuda_accuracy_suite.py \
  --build-label cuda-build-e72496d --label system-repeat-001 --suite system --gpu-uuid GPU-3fe63c80-9f4f-2642-6ba5-bb3da949e9ca
```

源码、binary/model/config SHA256、完整命令、每轮决策、最终发布、计时及 GPU 采样均在证据包中。13 项首次执行使用 `ae75210` 驱动，6 项扩展使用 `0a6911e` 驱动；SUMMARY 分开记录运行时代码与实验脚本身份。


## 最终版本完整复验

`e72496d` 收紧 staged result 驻留预算与 payload 销毁顺序，并增加返回结果持有预算、精简回执不保留预算的回归。最终 Windows **83/83**（9.48 s）、Linux **83/83**（16.50 s），NDK 构建 **26.637 s**，CUDA 增量 configure/build/CTest **34.272 s** 均通过。

GPU 2 在最终复跑前已被外来任务占用（约 6644 MiB / 92% 利用率）；守护程序等待后拒绝启动，**0 项推理运行**，没有终止外来进程。随后只读发现同一已授权主机的 GPU 0 空闲，显式选择 UUID `GPU-3fe63c80-9f4f-2642-6ba5-bb3da949e9ca`、独立 UUID 锁和 CUDA mask 完成复验。此切换不被解释为代码性能改进。

最终 **13/13 + 6/6 CUDA 检查通过**：

- 强制逐轮续跑的 14 步全部到 R4，56 段；对照 logits max-abs/RMSE/KL 为 0。
- 动态选择仍为 R2=3、R3=3、R4=8；累计已提交 round=47，实际前台 round=50，历史阻塞=1 次。
- 动态前缀修复的三条样本 KV 逐位一致、R4 probe logits 误差 0；46-token E1 和六 arm Strict 检查均通过。
- 最终 8-token 生成工作区间：Full R4 **348.011 ms**，动态 **470.681 ms**；仍未取得端到端提速。阈值仍未做任务质量校准。
- GPU 0 从 **00:45:00 CST** 开始，**00:48:11 CST** 清理；起始 33°C，2 s 采样峰值 **40°C / 2896 MiB**；清理 35°C / 1 MiB / 0%，本程序 PID 为空，锁已释放。

最终 CUDA CLI SHA256 `3d56ad3a928f4e70433c876eb30c4d81d82b6f8b1098783a010b32d0059ce155`；Android CLI SHA256 `9ad39f894b9ad9a2b215e254d48bc7c59570a5a0e73a12b5cc627fb13e91a7ba`；测试脚本 SHA256 `2ada7eb569f300e9b2ab11c4ddda559a492facea43b4389af7445f341e836dee`。所有原始成功、预检拒绝、GPU 切换和清理记录均保留在证据包中。
