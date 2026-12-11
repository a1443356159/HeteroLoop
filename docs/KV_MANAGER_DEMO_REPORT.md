# KvManager PLK110 Demo — 2026-12-11

**结果：真实模型的 KV 切分等价、Tool-Wait 异步补齐、自由生成和工具文本 Prefill 已拉通。过程中发现并修复了温控阻塞漏洞；修复前的越限记录保留，不计入安全通过结果。**

## 版本、环境与隔离

- KV 管理器基线：`fa0c17719c1dacb0018667a8db3cac838d5f9b1a`。最终温控修复版：`6ab584be57ea1c1f418df261b60267dba24505ec`。
- 只使用 `flint-1063:/home/yuanyiyan/heteroloop_v1_build/` 和 `PLK110 / 127.0.0.1:15002` 的 `/data/local/tmp/heteroloop_v1/`。其他主机、设备和主机 GPU 未运行测试。
- NDK r27c、SDK/Tools 和目标 OpenCL 沿用 M3 配置；SDK 仅使用已获授权的子目录。所有源副本、构建、临时文件和日志均留在独立构建目录。
- 实际交叉编译目标：`heteroloop heteroloop_replay heteroloop_android_cli htp-v81`；修复版配置和构建耗时 **23.988 s**。
- 修复版 CLI SHA256：`410f3e4e1987a8329e478d55c883839aef94758d351db9d7602a72166a505f50`。
- GGUF SHA256：`00eecef2dab71d8363fd627bd56dd34d61142eab94f233b45e5a054a2b52ed3a`。
- 每次设备操作持有 `device-15002.lock`，检查型号、进程、当前 HAL 温度和 MemAvailable；每轮之间额外预冷。最终脚本预冷目标为 NSP <=38 C，实际硬上限仍为 battery 40.5 / skin 43 / NSP 60 C、Thermal Status 0/1。

## 功能结果

以下最终五项使用修复版 `6ab584b`，CLI 和守护程序均正常退出。unit 是修复前同一 KvManager 基线的独立通过记录，未冒充修复版重跑。

| 阶段 | 结果 | 观察 |
|---|---|---|
| unit，B0，基线 `fa0c177` | PASS | 4 个 prompt token，Strict 通过；真实 Hexagon v81 + Adreno 840；DMA-BUF pattern readback verified=true |
| E1，B0，修复版 | PASS | 1+3、2+2、3+1 各自与 Full R4 的 **1,572,864 个 FP16 元素逐位相等** |
| demand-aware，B5/R2，400 ms | PASS | Strict 前缀在窗口内 **1 → 4**；工具返回后读取 **0.379 ms**、首次输出 **39.097 ms** |
| on-demand，B5/R2，400 ms | PASS | 窗口内 Strict 前缀 **0 → 0**；工具返回后追赶读取 **130.783 ms**、首次输出 **168.775 ms** |
| 自由生成，B0/R4 | PASS | 4 个 prompt token，**8 个真实自回归输出 token**；fixed_history=false；**11,124.040 ms** |
| 工具文本 Prefill + 生成，B0/R4 | PASS | 4 个 prompt + **13 个工具文本 token**，随后输出 **8 token**；含 400 ms Tool-Wait；**25,682.884 ms** |

Tool-Wait 两组的 CLI 工作区间分别为 **1,139.260 / 1,200.916 ms**，均包含 400 ms 窗口。demand-aware 在工具发出前已补齐 1 个 token，窗口中再补齐剩余 3 个；on-demand 从 0 开始。该单次、4-token 对照证明窗口内补齐及返回后追赶的链路行为，不能作为排除所有混杂因素的速度提升结论。

后台 Strict 补齐使用 **原生 HTP**。Adreno 后端实际初始化并完成 DMA-BUF pattern readback，但本轮未启用未经标定的 GPU Strict 数值合同，不据此声称 GPU 数值补齐或异构并发加速通过。

E1 守护程序包络耗时 **7.661 s**。demand/on-demand 包络耗时 **39.612 / 8.183 s**；前者包含这次重新部署后的冷 OpenCL 缓存初始化。包络含初始化、外部监测和拉取，不应直接当成模型计算耗时或与工作区间混用。

普通生成实际输出片段为 `\nBut the example output is "Hello`。工具文本后的输出字节及 token IDs 保存在 JSONL/摘要中。输入是原始 `Hello world.` 续写与预先提供的工具结果文件，没有执行外部工具，也没有进行 Chat Template/任务准确率验收。

## 真机发现的温控问题与修复

原始 `fa0c177` 的两次自由生成虽然 CLI 退出码为 0，原生 HAL 采样却分别记录到 **61.7 C / 60.6 C NSP**，同时 Android Thermal Status 仍为 0。外部两秒采样没有截获这些峰值，运行时 URGENT 又仍可走前台完整解码或原生 Strict 追赶。这两次运行违反预定温度上限，**仅保留为 bug 证据，不计为安全验收通过**；不能用最终重跑的安全结果抹掉这次越限。

修复包含：

1. URGENT 对前台解码、后台提交和 Strict 追赶都阻止新设备工作，包括 B0/固定深度等消融路径；已提交的图仍按正常设备边界排空。
2. 生成入口关闭设备 admission，并等待上一张图完成之后的新 thermal 样本；缺失/过期/未来样本、缺失 sensor family、状态不在 0/1 时不放行。
3. 主动保留余量：NSP >=52 C、battery >=39.5 C 或 skin >=41 C 暂停；分别降至 <=45 / 38.5 / 39.5 C 才恢复。等待超过 120 s 报错退出，不继续推理。
4. 增加新样本等待、温度迟滞、前台阻塞、Strict 阻塞与消融不可绕过检查的 Host 回归。

最终普通/工具两组生成的原生 NSP 采样峰值均为 **43.2 C**。分别有 **11 / 24 次**逐图新样本准入，放行样本全部满足 sample_ms > after_ms；累计安全等待 **9,849.680 / 22,870.622 ms**。本次安全重跑没有触发 52 C 的温度暂停分支；该分支通过 Host 注入测试，未故意加热手机重现过温。

因此上表自由生成耗时包含约一秒采样周期带来的节流，**不是无节流吞吐或性能验收结果**。

## 资源、温度与清理

- 修复版原生资源采样总峰值：battery **33.3 C**、skin **33.205 C**、NSP **56.3 C**；最后一个 NSP 峰值来自 demand 阶段，生成阶段为 43.2 C。
- 修复版最终五阶段及轮间检查的外部采样峰值：battery **33.3 C**、skin **33.327 C**、NSP **54.0 C**；Thermal Status 始终 **0**。
- 温度都是采样值，不是连续最大值；修复前后的峰值不混合统计。
- 双后端物理账本峰值为 **5,023,087,968 bytes**（约 4.68 GiB，包含保守 driver/workspace envelope）。最终阶段原生采样 RSS/PSS 最大值分别为 **631,619,584 / 608,278,528 bytes**；最小 MemAvailable **4,949,164,032 bytes**。这些指标与驱动物理驻留不是同一口径。
- 主机/设备 **12 个**模型、可执行文件、共享库及 smoke prompt 的 SHA256 匹配。
- `/data/local/tmp/heteroloop_v1/` 已删除，保存的检查返回 `REMOVED`；最终 ps 中推理匹配项为空，自有推理进程为 **0**。非阻塞独占 flock 重新获取成功、锁元数据为空，证明释放。
- 最终 thermalservice：battery **33.3 C**、skin **32.619 C**、NSP **37.8 C**、status **0**；MemAvailable **7,371,944 KiB**。

## 中止/重试记录

第一次 E1 数值计算完成后出现 `com.oplus.statistics.rom:infer1`（PID 25641），原始精确规则将其拦截，随后清理也被拒绝。该进程自然退出后，在未豁免的情况下重新运行的 E1 通过。用户随后明确允许**仅该完整进程名**例外；修复版守护程序落实了精确匹配，并测试了相似前缀、infer2 和附加参数仍被拒绝。没有终止该进程或其他外来进程。

过严的 36 C 预冷目标曾使控制脚本停留在空闲 37 C；最终改为 38 C。控制脚本重启时的一次锁竞争被非阻塞 flock 拒绝，没有并行设备推理或绕过锁；被拒绝记录也保留在证据中。所有最终接受的阶段均有独立起止、监测与进程检查记录。

## 验证与证据

Windows Host build、**66/66 CTests**、llama bridge 的 **10 个翻译单元 + 2 个 Android 条件分支**语法检查均通过。修复版还通过真实 NDK/后端链接及上述 PLK110 重跑。

[机器可读摘要](KV_MANAGER_DEMO_SUMMARY.json) · [完整日志、JSONL、温度、meminfo、smaps、ps、构建命令和 Host 验证](KV_MANAGER_DEMO_EVIDENCE.tar.gz)。归档 SHA256：`16df29c05ac83a2a480453163ad01054c95d6d004e410b14ea765e9c3996503c`。

所有设备 JSONL 继续使用 simulation=false / acceptance_signed=false；这轮完成短历史功能 demo，没有签署论文完整质量/性能验收。
