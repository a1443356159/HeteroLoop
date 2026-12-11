# PLK110 统一准入、配置与可复现 demo

2026-12-11。本轮代码已完成 Host 验证；PLK110 当前 ADB offline，**新版本尚未在手机执行，baseline 速率没有实测结论**。此前真机结果见 [KvManager demo](KV_MANAGER_DEMO_REPORT.md)，不可替代本轮验证。

## 每个设备提交入口的准入

`Sm8850DeviceFactory::CreatePair` 为 HTP Owner 和 Adreno Worker 安装同一个 `DeviceAdmission`。前台 token、原生 Strict 补齐、后台 HTP/GPU recovery、E1 直接 Owner 请求和 baseline 都经过 `ExecutionBackend::ExecuteAdmitted`；OpenCL 初始化中的 DMA pattern 自检也经过该门禁。Owner 初始化仍在所属线程完成。Mock backend 可以不安装 Android 门禁，便于 Host 注入测试；真实工厂始终安装且不允许移除或重复替换。

每次提交都请求在本次准入开始之后**才开始采集**的 thermal 样本，同时读取真实 MemAvailable。不能用上一图前开始、上一图后才返回的 HAL 查询冒充新样本；同一个样本也不能放行两张图。HTP/GPU 共用温度迟滞状态，但不持锁串行执行两种设备的计算。

| 项目 | 放行/暂停条件 | 恢复条件 |
|---|---|---|
| battery | >=39.5 C 暂停，外部硬上限 40.5 C | <=38.5 C |
| skin | >=41 C 暂停，外部硬上限 43 C | <=39.5 C |
| max NSP | >=52 C 暂停，外部硬上限 60 C | <=45 C |
| Thermal Status | 只允许 0/1 | 0/1 |
| MemAvailable | >=1536 MiB，可配置得更高 | 暂停后 >=配置 mem_reopen_mib（至少 2048 MiB，且 >=floor） |
| 样本 | 三类传感器齐全、有限非负数、非未来值、年龄 <=2 s | 重新取得合格样本 |

门禁超时 120 s；探针单次等待有界，取消可结束暂停。正常放行不再附加固定一秒睡眠：采集器按需唤醒，空闲时约每秒采集。实际探针耗时仍计入端到端时间。单张已提交图不能中途安全抢占，温度日志只是采样峰值；外部守护程序仍每约 2 s 检查硬阈值，超限只终止经路径核验的自有进程。

安全边界不能通过关闭 `resource_admission`、B0、`htp_full`、固定深度或 custom 实验绕过。`mem_floor_mib<1536`、`mem_reopen_mib<2048`、`thermal_urgent_level>4` 被拒绝。当前 GPU 数值合同未标定，SM8850 工厂拒绝 `allow_calibrated_gpu_strict=true`。

主机仍只使用 `flint-1063` 的隔离目录、15002 的独占锁和专用手机目录。每阶段前检查外来进程；仅用户允许的完整系统进程名 `com.oplus.statistics.rom:infer1` 例外。每阶段结束也核验温度、可用内存和零自有进程，不能仅依据 exit 0 认定通过。

## 配置合同

覆盖顺序是 defaults → B arm → 按顺序提供的 JSON → CLI。最后统一验证。

- `--experiment ablation` 为默认值，冻结 B0..B5 的六个功能开关：`adaptive_depth/demand_admission/resource_admission/hetero_repair/htp_full/profile_only`。JSON/CLI 若与所选 B arm 冲突直接报错，不再静默改成另一个实验。
- 单 arm 默认 B0=R4、B1..B5=R2；B0 的 `htp_full` 禁止 R1/R2/R3。单 arm 可以显式选择其他合法深度进行独立深度实验，必须记录 effective policy。矩阵固定 B0=R4、其余 R2，禁止共享深度覆盖。
- `--experiment custom --config configs/v1_full.json` 使用自定义策略，不携带 B 标签，也不运行 B 矩阵。自适应深度实验应使用这个入口；默认诊断 B arm 的固定深度不代表自适应策略质量。
- B1 关闭 `hetero_repair` 时不启动可选后台补齐；需要读取完整 KV 时仍允许原生 Strict 追赶。
- `configs/demo_b0.json` 至 `demo_b5.json` 是局部配置，不重写六个功能开关。统一 `graph_cache_enabled=true`、`token_safety_guard=false`、`timing_policy=demand_aware`；B0 R4、其余 R2。关闭 feature guard 是固定深度诊断口径，不是部署质量标定。
- `configs/demo_b5_on_demand.json` 仅把相同 B5/R2 诊断的补齐时机改为 `on_demand`。未标定的 GPU 结果不会冒充原生 Strict。

57 个策略字段仍可通过 `--help` / `PolicyConfig::ToJson` 查询。安全常数不计入可关闭的策略开关。

## 可复现构建与执行

先从 Windows 将经过提交的源码归档到隔离目录。`tools/build_plk110_remote.py` 接受该归档的 SHA256 和完整提交号，核验路径/散列后使用已有独立 llama fork、NDK r27c、Hexagon Tools 21.0.04 和目标 OpenCL 编译并打包。SDK/参考 fork 只读。命令参数示例中的身份值必须替换为真实值：

```sh
cd /home/yuanyiyan/heteroloop_v1_build
PYTHONDONTWRITEBYTECODE=1 python3 tools/build_plk110_remote.py \
  --archive source-COMMIT.tar --sha256 ARCHIVE_SHA256 --commit FULL_COMMIT \
  --label admission-build-UNIQUE

PYTHONDONTWRITEBYTECODE=1 python3 tools/run_plk110_suite.py \
  --manifest experiments/plk110_demo.json --label admission-demo-UNIQUE --stage
PYTHONDONTWRITEBYTECODE=1 python3 tools/run_plk110_suite.py \
  --manifest experiments/plk110_ablation.json --label admission-ablation-UNIQUE --stage
```

每条 suite 独占控制锁；每次 probe/stage/run/inventory/cleanup 再获取 `device-15002.lock`。未拿到锁即退出，不操作设备。阶段间预冷至 NSP<=38、battery<=39、skin<=40 C，最多 10 分钟；未冷却或传感器未知不开始实验。每次使用唯一 label，不覆盖既有 suite 证据。默认最后删除整个手机专用目录，只有显式 `--retain-package` 才保留。

demo 清单顺序为只读 weight audit → unit → E1 → demand/on-demand Tool-Wait 400 ms → 普通自由生成 8 token → 工具文本 prefill 后自由生成 8 token → 两种顺序的 baseline。消融清单按 B0..B5 各运行一次相同 400 ms 窗口诊断。两者都是 capacity=512 的短历史功能检查；窗口是模拟等待，工具文本来自文件，没有调用外部工具。每套执行前后核对主机/手机全部包文件 SHA256；再检查 JSONL 中真实设备标志、逐提交安全事件、3 组 E1 位级等价、Strict 和 baseline token 一致性；不会自动签署论文验收。

构建结果位于 `results/<build-label>/`，包含命令、构建日志和产物 SHA256；suite 总结位于 `results/<suite-label>/suite.json`。每阶段保存完整 console/JSONL、thermalservice、meminfo、smaps、ps、exit 和最终清理记录。设备 inventory 覆盖二进制、库、模型、profile、全部 config 和 prompt 的散列。

## baseline 应如何判断

新增 `--mode baseline --ablation B0 --config configs/demo_b0.json`，默认 warmup=2、measure=8、batch=1、R4。固定输入 token 序列依次送入两条路径，比较相同位置的 argmax token；两条路径都初始化同样的双后端驻留、CPU KV 和 hidden 预算。

1. reference：直接 HtpOwner + KvManager + 同一个 llama bridge Full R4。
2. runtime_b0：HeteroLoopRuntime 的 B0 Full R4。

这是一项**同 bridge 的调度开销对照**，不是独立 `llama_context` / `llama-bench` 标准基线。JSONL 明确记录 `reference_kind=same_bridge_full_r4` 和 `standard_llama_context_reference=false`。后续若要论证与原生 llama.cpp 吞吐相当，还需另外实现并验证对应 Ouro 架构、数值与 residency 一致的独立基线。

`baseline_step/summary` 分别给出：

| 字段 | 口径 |
|---|---|
| graph_compute_ms / graph_ms | 仅 ggml graph compute + synchronize |
| backend_wall_ms / backend_ms | import、建图/缓存、计算、readback 和 fence |
| admission_wait_ms / admission_ms | 新传感器采集与温度/内存暂停的总准入时间 |
| probe_ms | admission 时间内部的探针耗时，不可再与 admission 相加 |
| queue_ms | Owner 请求排队时间 |
| step_wall_ms | 该 token 从请求到提交并选择 token 的墙钟时间 |
| orchestration_ms | max(0, step_wall-backend-admission)，包含 queue/CPU KV 等 |

summary 排除 warmup，报告 graph/backend/end-to-end 三类 tok/s 和 graph 中位数。两次 baseline 交换 reference/runtime 顺序，以暴露顺序/温度偏差；样本仍少，不给统计显著性结论。capacity=512 只代表分配上限；默认测量位置是 2..9，不能与 profile 中 L512 的 70.81 ms/token 直接比较。

当前尚无本轮 baseline 数字，不能回答“速率正常”。连接恢复后应同时报告两条路径计算速率之比、安全等待、端到端速率、实际历史长度、温度、模型/代码/产物身份，而不是只给一个 tok/s。
