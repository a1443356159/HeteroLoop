# HeteroLoop V1.1 系统详细设计与实现规范（Full Paper & System Alignment）

2026-12-11 实现更新：后续用户指令已授权指定 PLK110 与 `flint-1058` 独立目录中的 CUDA 实验；下方暂停说明保留为评审时历史。当前 hidden checkpoint 使用 FP32（8 KiB/token，64 MiB payload 池），KV 仍为 FP16；下文 FP16 hidden 的旧估算不再适用于当前实现。两端共享逻辑、精度边界与实测结果见 [CUDA_ACCURACY.md](CUDA_ACCURACY.md)。

> **状态**：Design Freeze Review 草案 V1.1（对照《HeteroLoop 完整论文框架与系统设计方案 V1.0》全面对齐完善版；**所有手机与 4090 实验当前仍保持严格暂停**，等待 `D1–D9` 评审及 Codex 实现联调完成）。  
> **英文标题**：*HeteroLoop: Scheduling Elastic Recurrent Computation for On-Device LLM Agents*  
> **中文标题**：面向端侧语言模型智能体的弹性循环计算与异构资源调度系统  
> **标注约定**：文中 `[Verified Runtime / Empirical Baseline]` 严格引用已核验的 `PLK110 (SM8850)` 与 `RTX 4090` 实测数据；`[Proposed V1.0/V1.1 Design]` 代表系统设计规范与待通过 Batches `A–D` 消融验证的机制，严禁与实测事实混淆。

---

## §1 研究问题、四维核心抽象与实证约束

### 1.1 核心研究问题与四大关键词 `[Proposed V1.1 Design]`

端侧 LLM Agent 面临三大强约束：**Memory Capacity**（有限共享 RAM）、**Memory Bandwidth**（NPU/GPU/CPU 竞争共享 DRAM）与 **Foreground User Experience**（防止卡顿、丢帧与不可控尾延迟）。Loop Transformer 虽然通过重复执行共享物理层提供深度弹性，但直接早退会引入质量损失、历史 KV 缺失以及跨后端补齐的资源开销。因此，整篇论文的核心研究问题收敛为：

> **How can a mobile inference system jointly schedule present and future-dependent recurrent computation under quality, memory, and foreground QoS constraints?**  
> 在质量、内存和前台用户体验约束下，移动端推理系统如何联合调度**当前输出所需的循环计算**与**未来状态依赖的循环计算**？

系统设计的四个统一支柱（Four Pillars）：
1. **Elasticity（计算深度弹性）**：根据任务阶段与系统负载决定当前 Token/Chunk 执行几轮 Loop。
2. **Dependency（历史状态依赖）**：把提前退出产生的缺失 KV 转化为可控的债务、连续段依赖闭包与恢复检查点。
3. **Heterogeneity（异构硬件亲和性）**：依据计算收益、搬运开销与资源压力动态决定 NPU / GPU 分工。
4. **QoS（端侧资源保障）**：在保护前台 UX、热限与物理内存红线前提下完成 Agent 推理任务。

### 1.2 实证基线与 Batch 1 强制改写的三条设计公理 `[Verified Runtime / Empirical Baseline]`

| 维度 | `PLK110 (SM8850)` / `RTX 4090` 已验证基线 | 对系统设计的强制约束 |
| :--- | :--- | :--- |
| **设备与内存** | OnePlus `PLK110` (`SM8850`, Android `16`), `MemTotal: 15,475,008 kB` (`~14.76 GiB`), 空闲 `MemAvailable ~8.0 GiB` | 总工作集（权重 + KV + 镜像 + Hidden 池 + 前台应用）必须严守 `MemAvailable >= 1,536 MiB` 安全底线 |
| **模型与后端** | `Ouro-1.4B` (`Q4_0`, `physical_layers=24`, `loop_count=4`, `block_count=96`), HTP 常驻计算图权重 `746.26 MiB`; FP16 KV `192 KiB/tok/round`; `ggml-hexagon` (`v81`, DMA64, Decode `L=512` `76.56–76.95 ms`) + `ggml-opencl` (`Adreno 840`, `.cl_cache` `4.96 s` init / `0.12 s` first graph) | 主力采用 `Ouro-1.4B Q4_0` 同模型纵向对照；**严禁 `L >= 2048` 使用 OpenCL INT4** |
| **特征提取开销** | `E2.3` 实测增量特征 (`L=512 / 2048`) 仅 `3.618 ms`（`0.32%` TTFT）与 `11.785 ms`（`0.21%` TTFT） | 轻量因果特征可稳定运行于 Control Plane 在线回路 |
| **公理 1：输出错误不可逆** | `E1.3` (`384-tok GSM8K`, `n=16`): Full R4 `81.25% @ 10.56 tok/s`, **HTP Sync Backfill 虽与 Full 逐位一致却仍降至 `56.25%`** (`-25.00 pp`, `Δexit`) | KV 补齐不能挽救已错误提交的早退 Token；Method 1 必须配置独立的质量保护守卫 |
| **公理 2：固定 Lag 失效与依赖放大** | `E1.3` `Adreno Lag=4` 崩盘至 `12.50% @ 16.97 tok/s`; `phase11 E5.1` (`2.6B 8K UUID`): 跳过 `Tool-Wait` 预补齐召回从 `84.38% → 0.00%`; `phase08 E3.2`: 选择 25% 位置导致精确依赖闭包膨胀到 `96.5%–98.1%` | 废除固定 `Lag=4`，采用 **Span 连续段组织 + 左向右单调闭合 + Demand-Driven Causal Barrier** |
| **公理 3：尾延迟冲突与提交竞争** | `E4.2` (`n=3`): `B=8` 使 `Browser Scroll p99` 从 `11.07 ms → 66.43 ms` (`~6×`)、`WebGL p99` 从 `22.15 ms → 88.57 ms` (`~4×`); 等工作量 `Pause/Defer` 使两场景 `p99` 各降 `11.07 / 11.06 ms` 且 `Scroll p95` 在 `100–600 ms` 恢复；`E4` 暴露多线程调 DSP 响应队列错序 | V1.0 锁定 `B ∈ {1, 2, 4}`（`B=8` 严格门控于纯空闲与 Profile 支持）；软件强制 **Single HTP Submission Owner** |

---

## §2 形式化问题抽象、五项协同决策与三平面架构 `[Proposed V1.1 Design]`

### 2.1 二维弹性计算空间与变量契约

对最大循环数 $K$（默认 $K=4$）的 Loop Transformer，第 $i$ 个 Token 对应调度状态五元组：
$$1 \le d_i \le c_i(t) \le r_i \le K$$
- $d_i$：**Output Depth**（关键路径输出深度）。
- $r_i$：**Target KV Depth**（随 Agent 阶段与未来需求动态升降的目标持久深度）。
- $c_i(t)$：**Available KV Depth**（截至 $t$ 已实际计算并原子提交的最新轮次）。
- $\tau_i$：**Recovery Time**（实际补齐执行时机；允许推迟至空闲/Tool-Wait 或取消）。
- $a_i$：**Device Assignment**（分配给 HTP / GPU 执行，或直接复用/省略）。

### 2.2 为什么是联合调度而非模块拼接：五项协同决策

如果系统仅是将 Early Exit Gate、GPU 补齐队列和 QoS 限流器简单串联，将无法区别于现有工作的组合。HeteroLoop 通过联合状态估计同时产生以下 **五类协同决策（C2 核心体现）**：
1. **因未来补齐代价过高而放弃早退**：当即将进入深轮阶段、前台压力高且无空闲掩盖窗口时，即使 Chunk 可早退也原地跑满深轮（规避更高总代价）。
2. **因后续阶段保持浅层而大胆早退**：当 `Demand Estimator` 判断后续 `FINAL_RESPONSE` 等低风险阶段不需求深轮 KV 时，以 $(d_i, r_i) = (2, 2)$ 彻底消除剩余计算与债务。
3. **因 `Tool-Wait` 即将到来而策略性延后**：`TOOL_CALL` 期间暂缓高带宽占用，将其合并至 `Tool-Wait` 机会窗口集中清偿。
4. **因资源状态或负载形态跳变而切换执行设备**：根据前后场景、`HTP` 忙闲与 `GPU` 渲染抢占情况，在 `Mode A–D` / 双向恢复路径间路由。
5. **以连续段（Span）而非离散单 Token 提交**：通过合并相邻早退位置避免稀疏依赖闭包膨胀（`96.5%–98.1%`）与小批图启动碎片化。

### 2.3 三平面整体架构与三线程 Single HTP Owner 协议

```mermaid
flowchart TB
  subgraph APP["Agent Runtime & Frontend Telemetry"]
    STAGE["Agent Stage FSM (Planning / ToolCall / ToolWait / Reasoning / Final)"]
    FG["Online Probe (FrameMetrics / Memory Probe / HTP Inflation / Thermal)"]
  end

  subgraph CP["Control Plane (Thread 1: Coordinator)"]
    DE["Demand Estimator (Stage Prior + Causal Features + KV Risk)"]
    RM["Resource & Urgency Monitor (Pressure Tier ⊥ Debt Urgency)"]
    SCH["Two-Timescale Scheduler (Slow Planner + Fast Dispatcher)"]
  end

  subgraph EP["Execution Plane (HTP Thread 2 + GPU Thread 3)"]
    HTPO["Single HTP Submission Owner (Decode & Strict/Fallback Repair)"]
    GPUR["Adreno GPU Worker (Async Batch B in 1/2/4, B8 idle-gated)"]
    DQ["Dependency-Aware Recovery Queue (Span Jobs & Causal Barrier)"]
  end

  subgraph MDP["Memory & Data Plane (SM8850 Shared DRAM)"]
    WM["Weight Manager (Dual Baseline / Native Layout Share / Tile Repack)"]
    KVP["Paged/Dense Contiguous KV Planes (SpanKVVersion + Provenance)"]
    HSP["Hidden State Pool (Loop Boundary Checkpoints, Version-Tracked)"]
    ADP["Asymmetric Transport (DMA-BUF >= 2 MiB + FP16 Staging Writeback)"]
  end

  STAGE --> DE
  FG --> RM
  DE --> SCH
  RM --> SCH
  SCH --> HTPO
  SCH --> DQ
  DQ --> GPUR
  DQ --> HTPO
  HTPO <--> KVP
  HTPO --> HSP
  GPUR <--> KVP
  GPUR <--> HSP
  ADP <--> KVP
  WM --> HTPO
  WM --> GPUR
```

- **Thread 1 (Coordinator)**：唯一读写控制面状态、决策队列与 `MemoryLedger` 的线程；严禁直接触发硬件图计算。
- **Thread 2 (`Single HTP Submission Owner`)**：全进程唯一向 Hexagon v81 DSP 提交图与轮询 FastRPC 的线程；按优先通道处理控制（`Reset`/`Materialize`/`Invalidate`）→ 权威 `CommitRecovery` → Decode / HTP 补齐。**永不阻塞等待自身尚未执行的工作**（防死锁铁律）。
- **Thread 3 (`Adreno GPU Worker`)**：单在途图异步执行；每个 Dispatch Batch 边界实时检查 `RED`/`Cancel`；通过 `clFinish` + `AsymmetricTransport::PublishVisible`（release fence）确保 Staging DRAM 物理可见后，再向 Thread 2 提交版本发布请求。

---

## §3 Method 1：Chunk-Adaptive Loop Iteration `[Proposed V1.1 Design]`

### 3.1 严格区分三种 Chunk 粒度

| 粒度 | V1.0 建议配置 | 职责与约束 |
| :--- | :--- | :--- |
| **Decision Chunk** | $W_{\text{chunk}} \in \{1, 8, 16, 32, \infty\}$（V1 默认 **`16`**；作为核心消融旋钮） | 控制 Plane 多久重新决策一次默认输出深度 $\widehat{d}_j$：**支持三档决策粒度直接消融**：① **`Token-level` ($W_{\text{chunk}}=1$)**：逐 Token 独立早退（理论 FLOPs 最低，但易引发不连续碎片）；② **`Chunk-level` ($W_{\text{chunk}} \in \{8, 16, 32\}$)**：规则计算与局部突增 Token Guard 折中；③ **`Task / Stage-level` ($W_{\text{chunk}}=\infty$)**：按整任务或 Agent 阶段锁定默认深度（零段内切换开销，依赖 Stage Prior） |
| **Recovery Span** | 连续历史段 $W_{\text{span}} \in [4, 16]$ | 组织因果依赖闭合、版本追踪与队列合并粒度 |
| **Dispatch Batch** | $B \in \{1, 2, 4\}$（`B=8` 仅限特定空闲门控） | 真实硬件一次性提交的可中断微批（逻辑 Chunk 必须可拆为多个硬件 Batch） |

### 3.2 三层阶段感知路由（Stage Prior + Chunk Router + Token Guard）

1. **Layer 1 · Agent Stage Prior（默认策略表，非死规则）**：
   - `Thinking / Planning`、`Result Reasoning`：默认深轮（$R3/R4$），开启严格保护。
   - `Tool Calling`：默认尝试探索浅轮（$R2$，可配 `allow_r1_exit`），**但不得强制整个 Stage 设为 R1**，因为工具名选择与复杂参数生成仍需高深度，需由 Layer 3 实时兜底。
   - `Tool Wait`：暂停前向 Decode，窗口优先让渡给预补齐。
   - `Final Response`：按 `future_demand_probability` 动态深度并可设 $(d_i, d_i)$ 直接免除补齐。
2. **Layer 2 · Debt-Aware Chunk Router**：
   严格遵守自回归因果性，输入向量仅利用已提交历史特征与层间状态差：
   $$z_j = \left[s_{\text{stage}}, \; \bar{H}_{\text{logits}}^{(1)}, \; \bar{m}_{\text{logits}}^{(1)}, \; \bar{g}_{\text{exit}}^{(1)}, \; \overline{\Delta h}, \; d_{\text{prev}}, \; \text{qos\_tier}, \; \text{debt\_pressure}\right]$$
   在可行深度集合内最小化全代价（内生化跨时间债务开销）：
   $$J_{\text{chunk}}(d) = \widehat{T}_{\text{decode}}(d) + \lambda_{\text{risk}} \widehat{R}_{\text{exit}}(d) + \mathbf{1}_{[d < r_{\text{stage}}]} \cdot P_{\text{future}}(r_{\text{stage}}) \cdot (1 - \widehat{\eta}_{\text{overlap}}) \cdot \widehat{C}_{\text{repair}}(d \to r_{\text{stage}}, \text{qos\_tier})$$
3. **Layer 3 · Token Safety Guard 与快升慢降迟滞**：
   $$d_i = \max(\widehat{d}_j, d_i^{\text{safe}})$$
   - 当 `margin < τ_margin`、`entropy > τ_ent`、`exit_gate < τ_gate`、`far_attn > τ_far` 或处于 `protected_slot` 时，**当步立即升深至 R4**并锁定后续 `2` tokens；若连续 `2` 次触发危险，锁定整个当前 `W_chunk` 剩余长度。
   - 下调深度必须连续满足 `calm >= 8` 个低风险 Token 且处于 Chunk 边界。
   - **访存优化**：优先使用轻量 `Exit Gate`（与 R1 采样特征），避免每轮都全量调用完整 LM Head 增加额外 DRAM 带宽消耗。

### 3.3 Router 离线校准与碎片惩罚训练目标 `[Proposed V1.1 Batch A]`

V1.0 采用 Logistic Regression / LightGBM / 规则校准起手（避免引入大模型套娃）：
- **监督代理标签**（利用 Full Loop 教师模型）：$d_i^* = \min\left\{r : \operatorname{KL}(p_i^{(K)} \| p_i^{(r)}) \le \epsilon\right\}$ 结合 Top-1 一致性与任务标签过滤（并在 Free Running 任务准确率上完成终校准）。
- **窗口风险聚合**：$\widehat{R}_j(d) = \operatorname{Agg}_{i \in C_j} \widehat{R}_i(d)$（取高分位或窗口失败概率上界）。
- **训练目标**：
  $$\mathcal{L}_{\text{router}} = \mathcal{L}_{\text{risk}} + \lambda C_{\text{loop}} + \mu C_{\text{fragmentation}}$$
  显式惩罚会产生频繁升深和极小批碎片的早退轨迹。

---

## §4 Method 2：Dependency-Aware KV Recovery 与因果栅栏 `[Proposed V1.1 Design]`

### 4.1 Best-Available 复用与边际价值-闭包代价分离

读取语义遵循最近可用轮次复用（属已有基础机制，不作核心创新宣称）：
$$\widetilde{K}_{i,l}^{(r)}(t) = K_{i,l}^{(\min(r, c_i(t)))}, \qquad \widetilde{V}_{i,l}^{(r)}(t) = V_{i,l}^{(\min(r, c_i(t)))}$$

候选边际价值估计：
$$G_{i,r} = \mathbb{E}[\Delta Q_{i,r} \mid c_i, \text{future demand}] \approx I_i \cdot E_{i,r} \cdot P_r$$
真实系统调度执行成本必须按 **依赖闭包** 计算，而不是简单按被选 Token 个数相加：
$$\mathcal{C}(\mathcal{S}) = \operatorname{Closure}(\mathcal{S} \mid \text{available states}), \qquad W_{\text{recovery}}(\mathcal{S}) = \sum_{v \in \mathcal{C}(\mathcal{S})} C_v$$
- 因此 V1 系统采用四层分工：**Request/Stage 级决定是否需要深轮 KV**、**Token 级仅预留重要性与深度元数据**、**Span 级（`W_span ∈ [4, 16]`，左向右单调前沿闭合）组织依赖**、**Batch 级提交硬件**。Token-level Predictor 严格保留为后置可选扩展，待 Batch A 真实异构深度 Oracle 验证有足够净收益后再接入。

### 4.2 双重谱系元数据（Closure × Numeric Lineage）与 Debt 状态机

鉴于“基于旧近似 KV 算完的 R4 仍不等于精确 R4 轨迹”，`SpanKVVersion` 与槽级记录同时跟踪因果闭包、数值后端血统与传播失效版本：
- **核心字段**：`completed_depth`, `target_depth`, `exact_dependency`, `NumericClass (HTP_REFERENCE | CROSS_BACKEND_FP16)`, `ApproxQualityClass (EXACT_PREFIX | BOUNDED_WINDOW | REUSE_APPROX)`, `oldest_approx`, `prefix_epoch`, `commit_seq`。
- **失效传播（Invalidation Propagation）**：一旦某个前缀升级或重置导致依赖基准变化，后续基于旧近似前缀生成的深轮槽位或断点必须按版本拒绝提交或保守失效，禁止“随着时间变老就自动转正”。

```mermaid
stateDiagram-v2
  [*] --> REGISTERED : Early exit (d_i < r_i)
  REGISTERED --> REUSE_DORMANT : Future demand stays shallow
  REGISTERED --> READY_COALESCED : Coalesced into Span <= 16 & deps ready
  REUSE_DORMANT --> READY_COALESCED : Stage upshift / Strict escalation
  READY_COALESCED --> DISPATCHED_GPU : GPU affinity batch B admitted
  READY_COALESCED --> DISPATCHED_HTP : HTP affinity or Strict catch-up
  DISPATCHED_GPU --> READY_COALESCED : Preempted at Batch boundary (QoS RED)
  DISPATCHED_GPU --> COMPLETED_APPROX : Cross-backend FP16 or approx deps committed
  DISPATCHED_GPU --> COMPLETED_EXACT : Exact prefix + calibrated (if enabled)
  DISPATCHED_HTP --> COMPLETED_EXACT : HTP reference exact deps committed
  COMPLETED_APPROX --> READY_COALESCED : Upgraded to STRICT_RECOVERY
  READY_COALESCED --> CANCELLED_REUSED : Cancelled / Prefix epoch bumped
  COMPLETED_EXACT --> [*]
  CANCELLED_REUSED --> [*]
```

### 4.3 Demand-Driven Causal Barrier（三档读取模式）

| 读取模式 | 适用场景 | 放行规则 | 超时 / 未就绪处理 |
| :--- | :--- | :--- | :--- |
| **`STRICT_RECOVERY`** | `Planning`、`Result Reasoning`、触发 `Joint Gate v2` 的长距检索 | 历史前缀 $[0, t)$ 均满足 `completed_depth >= r`、`exact_dependency == true` 且符合严格数值谱系（V1 默认仅认 `HTP_REFERENCE`；`allow_calibrated_gpu_strict` 可作消融开关） | 先阻塞等待优先补齐，超过 `120 ms` 后切换为 **HTP-Direct Catch-up**（基于可靠检查点或重放已提交输入，**严禁重发输出或副作用**） |
| **`BOUNDED_APPROX`** | 一般性多步生成、工具参数构建 | 允许校准后的滑窗松弛 $L_{\text{slack}} \le 4$、有限继承近似范围及积压上界 `max_debt <= 16` | 超时 `40 ms` 触发增量追平；退化则按校准边界降级 |
| **`BEST_AVAILABLE`** | 低风险摘要、模板输出（如 `Trace A`） | 同 `prefix_epoch` 下存在最近可用物化层 `c_i(t) >= 1` 即可 | 零阻塞直接复用；关联 `REUSE_DORMANT` 债务可消去 |

---

## §5 Method 3：Resource-Aware Two-Timescale Scheduler `[Proposed V1.1 Design]`

### 5.1 系统 SLO 目标函数

$$\min_{\pi} \;\; \mathbb{E}[T_{\text{agent}}(\pi)] + \alpha \, \mathbb{E}[E_{\text{device}}(\pi)]$$
$$\text{s.t.} \quad Q(\pi) \ge Q_{\min}, \quad J_{\text{fg}}(\pi) \le J_{\max}, \quad P99_{\text{fg}}(\pi) \le D_{\text{fg}}, \quad M_{\text{peak}}(\pi) \le M_{\max}$$

在 V1 中上述约束为经验型 SLO 控制目标（非实时硬保证）。在无公开硬件 DRAM 带宽计数器时，使用 **在线前台探针（FrameMetrics/Choreographer + Memory Probe）+ HTP 步长膨胀率 $\rho_{\text{htp}}$ + 离线 Profile** 共同代理；**明确不在在线控制路径依赖高开销离线工具 `dumpsys gfxinfo`**（`gfxinfo` 仅用于离线评估复核）。

### 5.2 重要设计修正：正交分离「资源压力档位」与「作业债务紧迫度」

原初版将 `URGENT` 既用作内存/温控极端危机又用作任务升深紧急度。对齐 V1.0 方案，正式将两套正交信号解耦：

1. **Axis A · Resource Pressure Tier（系统资源压力状态，由硬件/前台探针驱动）**：
   - **`GREEN`（空闲）**：$\rho_{\text{htp}} < 1.12$ 且无活跃前景竞争。允许 $B \in \{1, 2, 4\}$；`B=8` 仅在实验开关启用、Profile 支持且余量充分时开放。
   - **`YELLOW`（轻度竞争）**：前台稳态绘制、未知探针保守态、$1.12 \le \rho_{\text{htp}} < 1.25$ 或 `Thermal == 3`。锁定 $B \in \{1, 2, 4\}$ 并增加资源罚项/批间隔（`10 ms` 冷却），优先偿还近 Deadline 任务；回退 `GREEN` 需 `250 ms` 稳定冷却。
   - **`RED`（前台紧张）**：`Scroll p95 >= 22.14 ms`、`WebGL p95 >= 33.21 ms` 或 $\rho_{\text{htp}} \ge 1.25$。**在 Dispatch Batch 边界立即暂停新的 GPU 后台补齐**（允许当前单批安全收敛）；恢复须经 `400 ms` 冷却期。
   - **`CRITICAL`（内存/热危急，`MemAvailable - resv < 1,536 MiB` 或 `Thermal >= 4`）** *(代码中原枚举保留 `QoS::URGENT` 别名并明确其资源语境)*：中止 GPU 协同并发并释放 GPU 动态工作区（回升至 `2,048 MiB` 方可解除）。
2. **Axis B · Debt Job Urgency（任务计算债务紧迫度，由即将升深 & Barrier Deadline 驱动）**：
   - 标识作业是否即将到期或在 `STRICT` 栅栏前形成关键路径阻塞。
3. **正交冲突仲裁原则**：
   - 当 **`Resource == RED/CRITICAL`** 与 **`Job == URGENT`** 同时发生时，**优先保护前台体验（不强行挤占 GPU DRAM 带宽）并接受 Agent 侧的等待、HTP 间隙自修或校准降级**，而不是虚幻假设 QoS 与零延迟可同时满足。

### 5.3 两时间尺度控制与 Batch 效用准入

- **快速控制（Graph / Dispatch Batch 边界，`< 0.5 ms`）**：检查 `RED/CRITICAL` 暂停信号、释放 Fenced 状态、响应取消指令，确保不可抢占硬件 Kernel 不中途撕裂。
- **慢速控制（Epoch `20 ms` / Agent Stage / Chunk 边界，`< 1.0 ms`）**：枚举有限合法候选配置（离线 Profile 查表 $P_e(B, L, r)$），按净效用最大化选择合法批次：
  $$C_{\text{batch}}(\mathcal{S}, e) = \lambda_t \widehat{M}(\mathcal{S}, e) + \mu_t \widehat{T}(\mathcal{S}, e) + \nu_t \widehat{I}_{\text{fg}}(\mathcal{S}, e), \qquad \mathcal{S}^* = \arg\max_{\mathcal{S}} \left[ \widehat{G}(\mathcal{S}) - C_{\text{batch}}(\mathcal{S}, e) \right]$$
  候选批次必须同时满足四项硬准入：① 因果依赖已就绪或随批闭合；② 连续耗时不超当前 QoS 容忍窗；③ 权重+KV+Hidden 峰值通过 `MemoryLedger` 租约审批；④ 不使关键债务超时。

### 5.4 四模式双向硬件亲和性（Request/Stage 级路由，`Mode A–D`）

HeteroLoop 不预设 NPU 永远唯一做 Decode、GPU 永远只做补齐，而是在离线单独+并发 Profile 表
$$P_e(B, L, r) = \{ T_{\text{exec}}, E_{\text{exec}}, M_{\text{traffic}}, I_{\text{fg}}, T_{\text{sync}} \}$$
支持下，在 **Request / Stage 粒度** 提供四模式亲和配置（V1 不做逐 Token 主设备频繁迁移）：

| 运行模式 | 主 Decode 后端 | 后台/补齐策略 | 典型适用工况 |
| :--- | :--- | :--- | :--- |
| **`Mode A · NPU-only`** | `Hexagon HTP` | `HTP` Decode + `HTP_REPAIR`（GPU 礼让给前台） | 前台持续 GPU 密集渲染 (`QoS=RED`)、或 `CRITICAL` 内存收缩期 |
| **`Mode B · NPU-centric`** *(V1 主力)* | `Hexagon HTP` | `GPU_BACKFILL` (`Adreno 840`) 异步合批补齐 | `Ouro-1.4B` 标准端侧 Agent 对话与后台并发 |
| **`Mode C · GPU-centric`** *(待测对照)* | `Adreno GPU` | `HTP` / 闲时混合补齐 | 若 Batch B 双向 Profile 测得特定长度 GPU Decode 更优时的备选 |
| **`Mode D · GPU-only`** *(对照基线)* | `Adreno GPU` | `GPU` Decode + Recovery（NPU 留给其他系统负载） | 纯 GPU 服务与 NPU 让步场景 |

*(单次作业级路由仍支持 `GPU_BACKFILL` / `HTP_REPAIR` / `DEFER_HOLD` / `DROP_TO_REUSE` 四动作协同。)*

---

## §6 Memory & Data Plane：权重共享、KV 平面与检查点架构 `[Proposed V1.1 Design]`

### 6.1 `Ouro-1.4B` (`L=2048`) 真实内存账本

完整内存构成遵循：
$$M_{\text{total}} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{hidden}} + M_{\text{activation}} + M_{\text{staging}} + M_{\text{runtime}}$$

以实测报告 `746.26 MiB` 图权重与 `192 KiB/tok/round`（FP16, $24 \times 16 \times 128 \times 2 \times 2$）估算 `L = 2048, K = 4` 核心静态数据规模（未计驱动私有副本、激活与共享页开销）：

| 权重配置模式 | 模型权重开销 | 4 轮完整 FP16 KV (`L=2048`) | 核心合计（不含驱动/激活/镜像） | 工程约束 |
| :--- | :--- | :--- | :--- | :--- |
| **双份权重布局** (`W_NPU + W_GPU`) | `~1,493 MiB` (`2 × 746.26 MiB`) | `1,536 MiB` | **`~2.96 GiB`** | 实现简单稳妥（V1 基线对照），但近 `3 GiB` 驻留极度挤压 `8 GiB` 可用内存 |
| **单份物理权重共享** (`W_shared`) | **`~746 MiB`** | `1,536 MiB` | **`~2.23 GiB`** | 可省约 `746 MiB` 权重占用；`8192 × 4` 则单 KV 即达 `6.0 GiB`，V1 严格锁定 `L <= 2048` |

### 6.2 异构权重共享的三套演进方案（Schemes A / B / C）

| 方案 | 架构方式 | 优缺点与采用准则 |
| :--- | :--- | :--- |
| **Scheme A · 双 Layout 独立权重** | NPU Layout + GPU Layout | 实现零风险，作为系统对比稳定 Baseline，但付出双份权重 RAM |
| **Scheme B · Native Layout 共享** *(首选探索目标)* | 让开放的 OpenCL GPU Kernel 直接读取闭源 NPU 的量化/分块原生物理布局 | 参考 `HeteroVDiff` 思路，避免修改闭源 NPU 算子。**必须首先通过 4 项底层可行性检验**：① HTP Runtime 允许访问/控制重排权重缓冲区；② 同物理内存可双映射至 HTP 与 Adreno；③ OpenCL Kernel 支持 NPU 原生 `Q4_0`/分块布局解释；④ HTP 图初始化不隐式拷贝第二份权重副本。*(注：`DMA-BUF` 零拷贝仅解决缓冲区映射，不自动解决 Layout 与内部副本问题。)* |
| **Scheme C · Canonical 主副本 + 有界重排工作区** | 保留单份规范权重 + GPU 侧小块 Tile 临时重排区 | 当 Scheme B 无法直接直读原生排布时的内存折中方案（用有界小重排带宽换掉 `746 MiB` 常驻副本） |

### 6.3 KV Cache 物理存储布局（V1 与 V2 两步走）

采用 **Logical Variable Depth + Physical Dense Planes（逻辑变深度、物理连续平面）**，保护 Hexagon HVX Attention 的连续访存优势（零算子修改）：
- **V1 正式方案（规则平面 + Copy-on-Reuse 物化 + 增量覆盖）**：
  - 提前分配规则连续 FP16 KV 平面（`L <= 2048`, `1,536 MiB`）；早退位置立即将最近可用轮次物化填充到深轮平面；GPU 补齐后通过 Staging（`B=4 786 KiB: 0.25–0.55 ms`）写入并在 `Single HTP Owner` 间隙原子覆盖发布。
  - **严格学术边界**：V1 机制已验证正确且不改算子，**但因预留深轮平面与复制填充，V1 本身不宣称降低了 KV 物理内存容量占用**。
- **V2 探索扩展（Demand-Allocated KV Planes / `256`-tok 按需页池）**：
  - 仅在浅层阶段不分配深轮物理页，待阶段升深时按 `256`-token 页粒度动态映射补齐；仅当容量收益高于平面构建与切换开销（Go/No-Go 门控通过）时方才启用。

### 6.4 Hidden State 恢复检查点池 & 与 HCache/NPUGen 的本质区分

- **只存 Loop 边界状态**：仅对存在未完成债务的 Token 保存其退出轮次的 Hidden State $h_i^{(d_i)}$（以 `d_model=2048` FP16 计仅 `4 KiB/tok`，`2048` token 满额仅 `8 MiB`，工程实现预留 `~64 MiB` 版本化环形池，遵循 **`live → fenced → free`** 安全生命周期：取消或仍在 GPU 执行中的槽位必须经硬件完成 fence 方可复用）。
- **依赖版本耦合**：若前方历史 KV 更新导致版本推进，依赖旧 KV 的历史 Hidden State 必须同步失效重算，不能当作精确断点。
- **与 `HCache` / `NPUGen` / `CacheFlow` 的本质差异**：
  - `HCache`（EuroSys 2025）与 `NPUGen` 保存的是**已经计算过的第 $l$ 层输入 $h_l$**，随后通过投影 $K_l = h_l W_K, V_l = h_l W_V$ 恢复被丢弃 KV；
  - HeteroLoop 保存的是**尚未执行的未来深轮 Loop 的边界断点 $h_i^{(d_i)}$**，必须穿过前序依赖的因果计算 $h_i^{(r)} = F_\theta(h_i^{(r-1)}, \text{KV}^{(r)})$ 真正跑完剩余循环轮次，且与动态深度缩减共同构成可省略/可延后的债务状态机。

---

## §7 论文贡献边界、评估基线、`D1–D9` 与 Go/No-Go 门禁 `[Proposed V1.1 Design]`

### 7.1 相关工作创新边界（防止审稿重叠质疑）

| 已有工作 | 已覆盖点（**不能单独宣称为原创**） | HeteroLoop 的真正系统定位（`C1 / C2 / C3`） |
| :--- | :--- | :--- |
| `Ouro` / `Best-Available KV` | 原生退出门控；最近可用轮次 KV 复用 | **C1**：系统刻画端侧循环弹性 × 依赖闭包膨胀（`96.5%–98.1%`）× 前台尾延迟冲突（`4×–6×`） |
| `CDB` / `Late Entry` / `LOON` | Loop 级合批；深轮缓存解耦；NPU 跨轮循环优化 | **C2**：**核心贡献**——将输出计算与未来依赖 KV 统一调度（上述 §2.2 五项协同决策） |
| `NPUGen` / `ElastiLM` | 异构 KV 重计算调度；面向 SLO 的弹性计算 | **C3**：面向手机端共享 DRAM + 无内嵌内核修改的规则连续执行架构、因果栅栏、非对称数据面与 Single HTP Owner |
| `Sereno` / `EdgePace` / `HeteroVDiff` / `HCache` | 带宽让步保护前台；NPU原生布局GPU共享权重；中间隐态恢复 | 在上述约束下首次围绕 **Loop 计算债务（弹性/依赖/可消除性）** 贯通完整端侧 Agent 闭环 |

### 7.2 三层评测 Baseline 矩阵（严格同架构与控制变量）

| 评测层级 | 对照组名称 | 验证目标 |
| :--- | :--- | :--- |
| **Layer 1：模型执行策略** | `Full R4`, `Fixed R2/R3`, `Native Early Exit`, `Best-Available`, `Sync Full Recovery`, `Async Full Recovery` | 分离早退自身质量损失（`Δexit`）与异步补齐引入的历史延迟误差（`Δasync`） |
| **Layer 2：核心系统 2×2 与控制面消融** | `B2: Async Full`（Demand 否 / Resource 否）、`B3: Demand-aware`（是/否）、`B4: Resource-aware`（否/是）、`B5: HeteroLoop`（是/是）；另增设独立机制消融：**① `Decision Granularity`（`Task/Stage-level` vs `Chunk-level 8/16/32` vs `Token-level W=1`）**；**② `Debt-Aware Chunk Router vs Native Gate`** | 保持底层 Runtime/数据面/依赖规则完全一致，纯洁证明双轴联合调度优于任一单轴，并定量验证 Chunk 粒度相对 Token 级与 Task 级的真实权衡 |
| **Layer 3：外部工作对照** | `LOON`, `Late Entry`, `NPUGen`, `Sereno`, `ElastiLM` | 明确区分可完整复现工作与在同一 Runtime 下的 *inspired / adapted baseline* |

### 7.3 Design Review（`D1–D9`）、Batches `A–D` 与 6 项 Go/No-Go 门禁

在开启后续真机实验前，严格按 `D1–D9` 评审清单逐项签字冻结后，仅开展 **A / B / C / D 四批收敛实验**（不再零散新开实验线）：

1. **Batch A · Model Demand**：验证 Chunk Router（`L_router` 碎片抑制）、Reasoning Guard 与真实异构深度 Oracle（对照 `E3-HetEE`）。
2. **Batch B · Hardware Architecture**：实测双向 GPU/NPU Profile（`Mode A–D`）、Scheme B 权重共享 4 项可行性验证、`L=2048` 实测物理 RSS/PSS 账本与异步数据面。
3. **Batch C · Recovery Scheduler**：真机验证 Demand-Driven Causal Barrier（vs 固定 `Lag=4`）、`E5.2` `Tool-Wait` 预补齐（`0/400/1000 ms` + 随机提前返回）与严格/近似两种负载分开计分。
4. **Batch D · End-to-End System**：完整 `E6` 2×2 联合调度 + 真实前台滑动/WebGL + 多阶段 Agent Workload（匹配质量、QoS 与内存条件）。

**6 项硬性 Go/No-Go 止损门禁（任一探索性模块不通过即可平滑退回，不推翻整套系统）**：

| 探索模块 | Go 条件 | No-Go 安全退回策略 |
| :--- | :--- | :--- |
| **Chunk Router** | 同质量下真正改善计算规律性或减少补齐碎片 | 退回 Stage Prior + 原生 Gate |
| **Token 级 KV 选择** | 真实异构早退下结合依赖闭包仍有明显净节省 | 彻底收敛至 Request / Stage / Continuous Span |
| **双向硬件主分工** | 不同场景各占优势且迁移成本可控 | 固定最优主 Decode 设备，仅保留后台动态准入 |
| **物理权重共享 (Scheme B)** | 切实大幅减少物理内存且不严重恶化算子延迟 | 实诚采用双副本（`2.96 GiB` 预算内）或单设备模式 |
| **动态深轮 KV 页表 (V2)** | RAM 容量收益明显高于平面重建与切换开销 | 冻结于 V1 静态连续平面（诚实不宣称 KV 省内存） |
| **联合调度核心** | 在匹配质量与前台 QoS 下优于单轴策略 | **触发研究定位复审** |

**冻结 V1.0 明确非目标（Out of Scope for V1.0）**：`INT4` 混合精度 KV 补齐、跨轮低秩 KV 重建、任意 Token 级物理 Ragged Attention 算子、逐 Token 高频主 Decode 设备迁移、大规模 Token 级预测器训练、复杂 RL 调度器。
