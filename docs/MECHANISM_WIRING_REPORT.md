# 机制接线与真机验证 — 2026-12-11

以 `96cf750` 为起点，本轮补上真实特征反馈、自由生成/工具文本 Prefill 和数值 NSP 温控，并修正了阻塞重试及监控误报。**Host 57/57 测试通过，NDK arm64 编译通过，以下五组 PLK110 验证退出码均为 0。** 仅使用 `flint-1063` 的隔离构建目录和 `127.0.0.1:15002` 的 `/data/local/tmp/heteroloop_v1/`；未运行其他设备或主机 GPU 任务。

## 本轮实现

**Method 1：真实特征反馈。** `model_features` JSONL 记录真实 R1 entropy、margin、far-attention 和可用的 exit gate。运行时只自动反馈同一 prefix epoch 内已提交的观察，后续路由仍检查位置和年龄。默认 `Features.valid=false`；桥接层未测到的值使用 NaN，JSON 中输出 null。测量值不自动获得 `calibrated_low_risk` 资格。当前模型实测 gate 为 null，因此完整自适应配置依然输出 R4。这完成了观察和反馈接线，没有完成训练/风险标定。

还修复了两个运行面问题：路由采用预览/提交，屏障阻塞或执行失败不推进迟滞；高熵、失效、过期或其他 guard 不通过的特征，不能仅凭一个 `calibrated_low_risk=true` 标记使用 Best-Available 读取。回归测试覆盖了先浅层、后高风险、Strict 补齐、同一位置重试的路径。

**Method 2：真实自由生成。** 新增 `--mode generate` 与 `--max-new-tokens`，直接将模型采样的输出 ID 送回下一次解码，支持 EOG、容量和生成数量终止。`--tool-result-file` 在 ToolIssued/Wait/Returned 事件及原生 Strict 屏障之后，对文件内容真实 tokenize/Prefill，再继续生成。生成实现由 Host 和 Android 共用；测试实际断言后端收到 `{4},{7},{0},{0}`，避免固定历史冒充自回归。日志保留 token IDs、可读 UTF-8 显示和精确字节 hex。

工具文件是**已提供的工具结果**，没有执行外部工具，没有自主 Agent 工具选择；本轮也未做任务准确率评测。输入仍是原始 `Hello world.` 加换行的续写，不是任务集或 Chat Template 评估。

**Method 3：NSP 数值温控。** 保留按名称读取 sysfs，新增后台 `ThermalMonitor`：当 skin/battery/NSP 家族不完整时，通过有界子进程读取 thermalservice 的当前 HAL 区段，排除缓存历史值。读取超时为 1200 ms，快照过期为 3 s；控制线程只读取邮箱。日志包含来源、时间、状态、完整性及数值。默认 level-4 阈值收紧为 skin 43 C、battery 40.5 C、NSP 60 C；HAL 全局状态为 0 也不会压低传感器级别。Host 测试用 NSP 61 C / HAL 0 验证了 URGENT，**没有故意把手机加热到该阈值**。

这是获得 dump 权限的 shell CLI 路径，不代表普通 APK UID 已获得 HAL 访问权限。前台帧率生产端和合格 HTP 膨胀基线仍缺，所以运行时继续如实输出 `probe_known=false`、`rho_htp=null` 和 YELLOW。

## 真机观察

| 最终验证 | 监控包络耗时 s，含初始化/采样/拉取 | 结果 |
|---|---:|---|
| mechanism-unit | 4.823 | PASS |
| mechanism-generate | 7.176 | PASS |
| mechanism-tool-final | 7.457 | PASS |
| mechanism-e1-final | 7.423 | PASS |
| mechanism-adaptive | 7.378 | PASS |

- 普通自由生成：4 个 prompt token，8 个模型输出 token；CLI Prefill/生成/采样区间 **1318.313 ms**，`fixed_history=false`。
- 工具文本：4 个 prompt token + **13 个真实工具文本 token**，随后生成 **8 token**；CLI Prefill/等待/生成/采样区间 **2913.716 ms**，含 400 ms 等待窗口，`external_tool_executed=false`。
- 完整自适应配置 `configs/v1_full.json`：8 token 生成通过，实际 feature 输出深度全部为 **R4**。首个 R1 观察 entropy **10.506242**、margin **0.130312**、far-attention **0.000000**，gate **null**、calibrated **false**。未因缺失证据提前退出。
- E1：1+3 / 2+2 / 3+1 均与完整 HTP R4 的 **1,572,864 个 FP16 元素逐位相等**；这是桥接层同后端 KV 诊断，并非独立标准 llama_context/质量验收。
- 原生温度采样来源确认为 **thermalservice**，同时出现 `nsp*`、`nsphmx*`、`nsphvx*`；完整性为 true。最终成功运行中的原生采样峰值：battery **30.400 C**、skin **30.861 C**、NSP **57.900 C**。
- 整轮外部监控采样峰值：battery **30.400 C**、skin **31.042 C**、NSP **57.100 C**；Thermal Status 始终为 **0**。温度是采样峰值，不是连续最大值。

一次开发期运行遇到真实监控误报：fork/exec 之间的自有 thermal helper 短暂显示为 `[heteroloop_andr]`，旧监控按外来进程规则终止了自有 CLI，退出码 143。修复后只允许**已验证专用 CLI 的直接子进程**中有限的 helper 名称；其他 PID、其他父进程和真正的推理程序仍被拒绝，启动前零外来推理进程要求不变。新增 4 组 Python 边界测试并重跑成功。原始中止日志和可能截断的尾部 JSONL 均保留，不作为通过证据。

## 复现

在隔离主机目录完成交叉编译及 package 同步后，使用守护运行器，不能绕开锁和温度检查：

```sh
python3 tools/plk110_bringup.py run --label free-8 --mode generate --extra --max-new-tokens 8
python3 tools/plk110_bringup.py run --label tool-8 --mode generate --extra --max-new-tokens 8 --tool-result-file prompts/tool_result.txt --tool-window-ms 400
python3 tools/plk110_bringup.py run --label adaptive-8 --mode generate --extra --max-new-tokens 8 --config configs/v1_full.json
```

NDK r27c、SDK/Tools 和 OpenCL 来源沿用 [M3 报告](PLK110_BRINGUP_REPORT.md)；SDK 目录叫 6.7.0.0，但 manifest 是 6.7.0.1。静态库、两个 CLI、v81 skeleton 和共享库均已链接。补丁生成器现在保留 M3 修复的 DSP 参数引用方式，生成补丁 **661 行**。Windows Release build、**57/57 CTests**、桥接 **10 个 TU + 2 个 Android 分支**通过。

最终专用手机目录已删除，完整 ps 检查无残留推理进程，锁已释放；外来进程击杀数为 0。清理后 battery/skin/NSP **30.400/30.130/35.100 C**，MemAvailable **8,551,716 KiB**。模型、CLI 和共享库 host/device SHA256 已比对。

[机器可读摘要](MECHANISM_WIRING_SUMMARY.json) · [完整日志与构建证据](MECHANISM_WIRING_EVIDENCE.tar.gz)，归档 SHA256 `1b4d50aa787c75beefc2f08e82d894586f3d5305a8b2ee43bd8277a7f284488b`。此前 M3 与超参数实验报告保留原始提交/证据身份，不用本次结果覆盖历史性能数据。

## 尚未完成

1. 训练好的 Joint Gate、模型/任务绑定的 held-out 风险标定、同 token 先 R1 再动态续跑。
2. 实际前台 App 滑动/WebGL 帧率生产端，以及独立、无竞争的 HTP 基线和 GREEN 准入。
3. 完整外部工具执行器、工具协议/任务正确率评测；GPU FP16 Strict 误差合同。
4. 大前缀 DMA 图执行、带宽与故障生命周期；Dormant checkpoint 驱逐/重建；Scheme B/C、实测驱动私有内存、多会话/Ragged 与 8K 分页。

校正原清单：当前 DMA 路径是 KHR FD 导入加 GPU 私有平面复制，4 KiB pattern 回读早已实机通过；不是仅堆探测，也没有证明权威 KV/权重零拷贝。驱动侧已有预算 envelope，精确物理驻留仍未知。
