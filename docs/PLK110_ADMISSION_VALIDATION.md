# PLK110 统一安全准入验证记录

2026-12-11。源码提交 `ca16d0aba7a7b8b38dd8b1b7a65c7e8716db0563`。

**Host 与真实 Android 交叉编译/链接通过；本轮设备验证未执行，baseline 速率尚未测量。** 15002 于北京时间 21:20:23 再次检查仍 offline。没有把此前手机结果算作当前版本的通过结果。

## 已实现和已验证

- HTP/GPU 各实际提交路径共用不可关闭的 DeviceAdmission，覆盖前台、直接 Owner、Strict 和异步 recovery；OpenCL 初始化 DMA 自检也准入。新样本必须在当前准入之后开始采集，状态只允许 0/1，传感器缺失/未知/过期关闭准入。按需采集替代旧版固定一秒节流；单图不可中途抢占，安全暂停仍保留。
- NSP/battery/skin 的主动暂停阈值为 52/39.5/41 C，恢复为 45/38.5/39.5 C。硬上限仍为 60/40.5/43 C。内存 floor>=1536 MiB，reopen>=2048 MiB，可提高但不可降低。设备 GPU Strict 未标定时禁止开启。
- 修复 JSON/CLI 覆盖 B-arm 开关导致实验名与实际功能不符的问题；custom 策略明确不带 B 标签；B0 固定 R4、矩阵其他 arm 固定 R2。B1 不再触发可选后台补齐。
- 提供 9 阶段 demo、6 阶段消融清单、7 个局部 demo 配置，以及有独占锁、预冷、文件 SHA256 核验、逐阶段 JSONL 验证与最终清理的执行器。工具等待为模拟窗口，工具结果来自文件；未执行外部工具。
- baseline 将纯 graph、backend、探针/安全准入、排队和端到端墙钟分开，交换 reference/runtime 顺序；参考是同 bridge Full R4，对照 runtime B0，不是标准 llama_context 基线。

完整参数与命令见 [可复现 demo](PLK110_REPRODUCIBLE_DEMO.md)。

| 检查 | 观察结果 |
|---|---|
| Windows `cmake --build --preset host --parallel 6` | 通过 |
| `ctest --test-dir build/host --output-on-failure --parallel 4` | 71/71 通过，0 失败 |
| `verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp` | patch 可应用，10 个翻译单元 + 2 个 Android 条件分支通过 |
| flint-1063 NDK r27c、Hexagon Tools 21.0.04、OpenCL 交叉构建 | heteroloop / replay / android_cli / htp-v81 全部通过，31.150 s |
| ELF 检查 | CLI、libllama 为 AArch64；DSP skeleton 为 Qualcomm Hexagon，flags=0x81 |
| CLI 动态依赖 | 包含 llama/ggml/Hexagon/OpenCL/c++_shared，无 libomp 依赖 |
| Host package | 56 个文件 SHA256 记录，包括模型、库、配置和 prompts |
| 当前版本 PLK110 实验 | 0 次；全部待设备连接恢复 |

跨编译在 `/home/yuanyiyan/heteroloop_v1_build/` 完成；完整 CMake 命令、环境对应的 SDK 路径、构建日志和所有散列见摘要与证据。此次真实 NDK 编译没有发现新的编译/链接错误。系统未安装普通 readelf，改用 NDK 自带 llvm-readelf 检查 ELF；该变化不涉及项目代码或系统安装。

## 断连检查与结论边界

SSH 正常，主机没有重启迹象。15002 返回 `error: device offline`。仅对 15002 做过一次有界重连：disconnect 成功，connect 10 s 超时，随后仍 offline；没有重启全局 adb server，没有操作其他设备。

本轮没有部署或启动手机实验。最后检查能重新获取设备锁，锁元数据为 0 bytes；构建锁也能重新获取。手机离线时无法取得当前 boot/adbd、温度或进程证据，因此无法区分手机重启、adbd 故障或转发链路故障，**也无法认定实验导致断连**。

此前最终 demo 的低温清理记录和零进程证明在 [旧版实测报告](KV_MANAGER_DEMO_REPORT.md) 中；它是历史证据，不代表当前手机状态。旧版也记录过修复前 NSP 超限，未抹去该事实。没有可靠时间线把那次超限与当前断连相连。

连接恢复后还需实际执行两个 suite，取得当前起止/峰值温度、ps、内存、E1、Tool-Wait、B0..B5 和 baseline 数据，再完成手机清理。baseline 的 graph tok/s、端到端 tok/s 目前均为 null，不能宣称速率正常。

[机器可读摘要](PLK110_ADMISSION_SUMMARY.json) · [证据归档](PLK110_ADMISSION_EVIDENCE.tar.gz)，SHA256 `93ab1daa625828a6fe633014ba28c7543556bd24c0972db444f983c339ba0245`。
