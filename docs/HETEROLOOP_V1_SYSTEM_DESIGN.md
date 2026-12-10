# HeteroLoop V1.0 系统详细设计与实现规范

> **状态**：Design Freeze Review 草案（**所有实机与云端实验当前处于严格暂停状态**，未启动任何测试，等待本规范完成 `D1–D9` 审查后按 Post-Design Batches `A–D` 推进）。  
> **论文标题**：*HeteroLoop: Scheduling Elastic Recurrent Computation for On-Device LLM Agents*  
> **标注约定**：文中所有 `[Verified Runtime / Empirical Baseline]` 均来自当前已验证的 `PLK110` (`SM8850`) 与云端 `RTX 4090` 实测数据；所有 `[Proposed V1.0 Design]` 均代表尚待实现与消融验证的 V1.0 系统设计方案，严禁与已测结果混淆。

---

## §1 设计范围、硬件基线与实证约束

### 1.1 目标硬件与模型画像 `[Verified Runtime / Empirical Baseline]`

| 维度 | 当前实测基线 (`agent_server_v1` / `hw_mech_v1` / `batch1_e1_e23_e4`) | 对 V1.0 设计的硬约束 |
| :--- | :--- | :--- |
| **设备平台** | OnePlus `PLK110` (`OP60FFL1`, SoC `SM8850`, platform `canoe`, Android `16`) | 统一共享内存体系，CPU/HTP/GPU 竞争同一 DRAM 控制器 |
| **系统内存** | `MemTotal: 15,475,008 kB` (`~14.76 GiB`)，空闲可用 `MemAvailable ~8.0 GiB` | 峰值模型 + 双份/混合后端 KV + 镜像缓冲必须留足安全裕量，严禁触发 Android `LMK` |
| **主力模型** | `Ouro-1.4B` (`ouro-q4.gguf`, `MOSTLY_Q4_0`, `physical_layers=24`, `loop_count=4`, `block_count=96`) | $K=4$ 共享栈循环；结构层面按 $24$ 个物理层 × $4$ 轮逻辑槽位管理 KV |
| **模型权重体量** | HTP 常驻计算图权重报告 `746.26 MiB`；每 Token 每轮 FP16 KV 估算 `192 KiB/tok/round` | 同进程异构部署若无权重驻留控制，双副本 + KV 峰值将挤压前台 App 内存 |
| **关键路径后端** | `ggml-hexagon` (`Hexagon v81`, DMA64, Domain `1000`, `kv=f16`, `flash_attention=true`, `cpu_threads=1`) | 仅单通道安全提交；Decode: `L=512` 约 `76.56–76.95 ms/tok`；`fused-4`: `L=512` `89.78 ms`，`L=2048` `169.64 ms` |
| **协同补齐后端** | `ggml-opencl` (`Adreno (TM) 840`)，已验证同进程异构执行 + 持久化 OpenCL 二进制缓存 (`4.96 s` init / `0.12 s` first `B=4` graph) | **严禁在 `L>=2048` 使用 OpenCL INT4**（写回不降干扰反增算子开销）；FP16 写回按包大小走非对称数据面 |
| **双轴特征开销** | `E2.3` 实测 incremental feature extraction：`L=512` 为 `3.618 ms`（`0.32%` TTFT），`L=2048` 为 `11.785 ms`（`0.21%` TTFT） | 轻量特征提取可直接驻留 Control Plane 在线回路，不构成瓶颈 |

### 1.2 Batch 1 真机实验强制改写的三条设计公理 `[Verified Runtime / Empirical Baseline]`

1. **公理 1（Output Error Irreversibility）**：`E1.1/E1.2/E1.3` 在 `PLK110` 证明：即使 `HTP Sync Backfill` 对 KV 达到逐位一致（`KV rel L2=0.000000`, `cos=1.000000`, `Top-1=100.00%`），自由生成 `384-tok GSM8K` 仍从 Full R4 `81.25%` 跌至 `56.25%`（`-25.00 pp`，主要误差来自 `Δexit`）。**结论**：KV 补齐无法挽回已经错误提交的输出 Token；Method 1 必须具备独立的推理输出安全守卫，且早退阈值需感知未来补齐代价。
2. **公理 2（Failure of Fixed-Lag Async Repair）**：`Adreno Async Lag=4` 在 `GSM8K` 上从 `56.25%` 崩盘至 `12.50%`（尽管吞吐升至 `16.97 tok/s`）。与此同时，`phase11 (E5.1)` 在 `2.6B 8K UUID` 验证跳过 `Tool-Wait` 预补齐会导致召回从 `84.38%` 跌至 `0.00%`（`-84.38 pp`），而 `E3.2` 显示 Token 级 `25%` 选择性补齐的精确依赖闭包膨胀到 `96.5%–98.1%`。**结论**：V1.0 必须废除固定 `Lag=4`，采用 **Span 级组织 + 需求驱动因果栅栏（Demand-Driven Causal Barrier）+ 精确依赖版本追踪**。
3. **公理 3（Shared-DRAM Contention & HTP Serialization）**：`E4.2` 真机测量证明：`B=8` 虽在离线带宽均摊最好，却令真实前台 `Browser Scroll` 帧间隔 `p99` 从 `11.07 ms` 恶化到 `66.43 ms`（约 `6×`），`WebGL Render` `p99` 从 `22.15 ms` 恶化到 `88.57 ms`（约 `4×`）；而等工作量（`64` tokens）下 `Pause/Defer` 可使 `p99` 下降 `11.06–11.07 ms`，且 `Scroll p95` 在 `100–600 ms` 内回落到 `11.07 ms`。此外，`E4` 暴露了同进程多线程向 DSP 发送请求导致响应队列错序的竞争缺陷。**结论**：V1.0 默认补齐批大小收紧为 `B ∈ {1, 2, 4}`（`B=8` 严格限定于亮屏空闲 `GREEN` 且无前台活跃态），且必须在软件层面强制 **Single HTP Submission Owner**。

---

## §2 形式化问题抽象与三平面系统架构 `[Proposed V1.0 Design]`

### 2.1 二维弹性计算空间与统一状态符号

对于最大循环次数为 $K$（`Ouro-1.4B/2.6B` 默认 $K=4$）的 Loop Transformer，第 $i$ 个 Token 并非不可分割的串行单元，而是对应以下五元组状态：

- $d_i \in \{1,\dots,K\}$：**Output Depth**（生成 Token $i$ 时关键路径实际执行的 Loop 轮数）。
- $r_i \in \{d_i,\dots,K\}$：**Target KV Depth**（随 Agent 阶段变化动态更新的期望持久 KV 深度）。
- $c_i(t) \in [d_i, K]$：**Available KV Depth**（时刻 $t$ 已经物理完成并提交发布的最新可用 KV 轮次）。
- $e_i \in \{\text{HTP}, \text{GPU}, \text{NONE}\}$：**Recovery Device Assignment**（剩余轮次 $c_i(t)+1 \to r_i$ 的执行后端）。
- $\tau_i \in \mathbb{R}_{\ge 0} \cup \{\infty\}$：**Recovery Schedule Time**（执行时机；$\infty$ 表示当前暂存 `DEFERRED` 或直接接受 `REUSE`）。

在仅向上补齐的单调假设下：
$$1 \le d_i \le c_i(t) \le r_i \le K$$

> **核心不变量**：HeteroLoop 调度的物理实体不是"KV 字节块"，而是尚未执行的 **Remaining Loop Compute** $C_{\text{rem}}(i,t) = (r_i - c_i(t))_+$；输出深度 $d_i$ 的决策必须内生化后续偿还 $C_{\text{rem}}$ 的预期系统开销。

### 2.2 三平面整体架构与控制流图

```mermaid
flowchart TB
  subgraph APP["Agent Runtime & Frontend UX"]
    STAGE["Agent Stage FSM (Planning / ToolCall / ToolWait / Reasoning / Final)"]
    FG["Foreground App QoS Probe (Choreographer / SurfaceFlinger / Thermal)"]
  end

  subgraph CP["Control Plane (CPU Thread 1: Coordinator & Scheduler)"]
    DE["Demand Estimator (E2.3 Features + Stage Prior + KV Risk Gate)"]
    RM["Resource Monitor (QoS Tier: GREEN/YELLOW/RED/URGENT + DRAM Budget)"]
    SCH["Two-Timescale Elastic Loop Scheduler"]
  end

  subgraph EP["Execution Plane (HTP Thread 2 + GPU Thread 3)"]
    HTPO["Single HTP Submission Owner (Decode & Sync/HTP Repair)"]
    GPUR["Adreno GPU Recovery Worker (Async Batch B in 1/2/4/8)"]
    DQ["Dependency-Aware KV Debt Queue (Span Jobs & Causal Barrier)"]
  end

  subgraph MDP["Memory & Data Plane (Unified Shared DRAM)"]
    WM["Weight & Graph Residency Manager"]
    KVP["Versioned Contiguous KV Planes (R1..RK + Exact Epoch)"]
    HSP["Hidden State Pool (Resume States at Depth d_i)"]
    ADP["Asymmetric Transport (DMA-BUF Mirror + Staging Writeback)"]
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

### 2.3 三线程并发模型与 Single HTP Submission Owner `[Proposed V1.0 Design + Fixed E4 Race]`

为彻底消除 `E4` 期间复现的 Hexagon DSP 响应队列竞争（多线程并发 `rpcmem`/FastRPC 提交导致响应失序），V1.0 强制实施 **严格单提交所有权与 Lock-Free/Mutex 分工**：

| 线程角色 | 绑定设备与 CPU 亲和性 | 唯一职责 | 禁止事项 |
| :--- | :--- | :--- | :--- |
| **Thread 1: Coordinator Thread** | Big/Prime Core（低微秒级调度延迟） | 运行 `Demand Estimator`、`Resource Monitor`、`Elastic Loop Scheduler`；维护 `KV Debt Queue`；分发 Decode 命令给 HTP、分发 Recovery Batch 给 GPU 或 HTP 队列 | 严禁直接调用 `ggml_backend_graph_compute(htp)` 或 `clEnqueueNDRangeKernel` |
| **Thread 2: HTP Owner Thread** | `Single HTP Submission Owner` (`cpu_threads=1`) | **全进程唯一允许向 Hexagon v81 DSP 提交图与轮询 FastRPC 完成的线程**；按顺序串行执行 `Prefill`、`Decode(d_i)`、以及被路由回 HTP 的 `HTP_REPAIR` / `HTP_PREBACKFILL` | 严禁被 GPU 线程阻塞超过 Barrier 超时上限；严禁与其它线程共享未锁保护的 HTP scratch buffer |
| **Thread 3: GPU Worker Thread** | `Adreno (TM) 840` (`ggml-opencl`) | 从 `Debt Queue` 拉取 `GPU_BACKFILL` Batch ($B \in \{1,2,4,8\}$)；执行 Prefix Sync (`DMA-BUF`)、OpenCL 图计算、Staging KV 写回与版本原子提交 | 严禁访问未冻结/正在被 HTP 覆写的活跃 Hidden State 槽位；严禁在收到 `QoS == RED/URGENT` 后继续下发新 Batch |

**因果同步原语（Atomic Epoch & Acquire-Release Fence）**：
- 每个物理 `KVVersion` 槽位以单调递增 `uint64_t commit_seq` 发布（GPU Worker 通过 OpenCL `clFinish` 确定 Staging 拷贝入 DRAM 物理可见后，再执行 `std::atomic_store_explicit(&slot.meta, new_meta, std::memory_order_release)`）。
- HTP Owner 在提交第 $r$ 轮 Attention 前仅需一次 `memory_order_acquire` 读取各 Span 的 `KVVersion`；若未达到 Barrier 要求，HTP Owner 挂起于条件变量 `cv_barrier`（带超时退避），或依策略执行降级/本地自修，绝不脏读半写入 KV。

---

## §3 Method 1：Debt-Aware Chunk-Adaptive Loop Iteration `[Proposed V1.0 Design]`

### 3.1 为什么重写 Early Exit：保护输出正确性与抑制碎片化

`E1.3` 已证实仅靠 KV 补齐不能挽救错选输出的早退 Token，且 `E3.2`/`E4` 证明细碎不连续早退会放大依赖闭包与算子碎片化。因此 V1.0 采用 **三层门控 + 迟滞（Hysteresis）+ 跨时间成本内生化**：

1. **Layer 1 — Agent Stage Prior（阶段先验预算）**：由 `Agent Runtime` 传入离散阶段枚举 `stage_id`，映射初始默认深度范围 $[d_{\min}^{\text{stage}}, d_{\max}^{\text{stage}}]$ 与 KV 安全模式（见 §4.3）：
   - `STAGE_PLANNING` / `STAGE_RESULT_REASONING`：$[3, 4]$，`STRICT_RECOVERY`。
   - `STAGE_TOOL_CALL`（JSON key/模板填充段）：$[1, 3]$，但由 Layer 3 对工具名/参数值槽位动态抬升；`BOUNDED_APPROX`。
   - `STAGE_TOOL_WAIT`：暂停前向 Decode，释放全算力用于机会性清偿 KV Debt。
   - `STAGE_FINAL_RESPONSE`：$[2, 4]$，依任务等级采用 `BOUNDED_APPROX` 或 `BEST_AVAILABLE`。
2. **Layer 2 — Chunk Router（决策粒度 vs 执行粒度严格解耦）**：
   - **Decision Chunk $W_{\text{chunk}} \in \{8, 16, 32\}$**：仅代表"多少个 Token 重新评估一次默认输出深度 $d_{\text{default}}$"，默认 $W_{\text{chunk}} = 16$；**绝不代表一次性向 GPU 提交 16 或 32 Token 的补齐图**（硬件提交另受 Dispatch Batch $B \le 4$ 约束）。
   - **纯自回归因果特征 $z_j$**（仅允许使用历史已生成 Token 及当前已计算特征，复用 `E2.3` 已验证的低开销特征路径）：
     $$z_j = \left[s_{\text{stage}}, \; \bar{H}_{\text{logits}}^{(1)}, \; \bar{m}_{\text{logits}}^{(1)}, \; \bar{g}_{\text{exit}}^{(1)}, \; \text{far\_attn\_mass}^{(1)}, \; d_{\text{prev}}, \; \text{qos\_tier}, \; \text{debt\_pressure}\right]$$
   - **Debt-Aware 目标代价决策**（把"早退产生的未来偿还成本"直接计入 Chunk 深度选型）：
     设在当前 Chunk 选定默认深度 $d \in \{1,2,3,4\}$，期望全代价为：
     $$J_{\text{chunk}}(d) = \widehat{T}_{\text{decode}}(d) + \lambda_{\text{risk}} \widehat{R}_{\text{exit}}(d) + \mathbf{1}_{[d < r_{\text{stage}}]} \cdot P_{\text{future}}(r_{\text{stage}}) \cdot (1 - \widehat{\eta}_{\text{overlap}}) \cdot \widehat{C}_{\text{repair}}(d \to r_{\text{stage}}, \text{qos\_tier})$$
     其中 $\widehat{\eta}_{\text{overlap}} \in [0, 1]$ 由 `Resource Monitor` 根据当前空闲周期 / Tool-Wait 预期与 QoS 压力动态估计；当 QoS 处于 `RED` 或无空闲掩盖窗口且即将进入深轮阶段时，$\eta_{\text{overlap}} \to 0$，Scheduler 会自动倾向原地直接跑满 `HTP` 深轮，避免制造无法低成本偿还的 KV 债务。
3. **Layer 3 — Token Safety Guard + Hysteresis（防止窗口内难 Token 误伤）**：
   - 在运行至 $r = d_{\text{default}}$ 轮时检查单步门控指标（Ouro 原生 `exit_gate` 累计概率 + R1 阶段已检出的低 margin / 高熵代理；避免每轮无条件调用全词表 LM Head 造成 DRAM 浪费）：
   - **快升慢降迟滞规则**：
     - 若检测到单 Token 不确定性超过安全阈值（`margin < τ_margin` 或 `entropy > τ_ent`），**立即**在当前 Token 原地升深 $d_i = \min(K, \max(d_{\text{default}}, d_i^{\text{safe}}))$；连续 `2` 个危险 Token 触发本 Chunk 剩余部分的深度锁定上调。
     - 若连续低于风险阈值，必须连续满足 `HysteresisWindow = 8` 个低风险 Token 才允许下调 `d_default`，防止高频深度抖动撕裂连续 KV 补齐段。

### 3.2 Method 1 C++ 核心接口骨架 `[Proposed V1.0 Design]`

```cpp
namespace heteroloop::control {

enum class AgentStage : uint8_t {
  PLANNING = 0,
  TOOL_CALL = 1,
  TOOL_WAIT = 2,
  RESULT_REASONING = 3,
  FINAL_RESPONSE = 4
};

struct ChunkRouterInput {
  AgentStage stage;
  float r1_logits_entropy;      // E2.3 verified CPU cost ~1.19 ms at L=512
  float r1_top1_top2_margin;
  float ouro_exit_gate_prob;
  float far_attention_mass;     // From E2.2-v2 long-range guard
  uint8_t prev_chunk_depth;
  uint8_t qos_tier;             // 0:GREEN, 1:YELLOW, 2:RED, 3:URGENT
  float pending_debt_loops;
  float est_overlap_ratio;      // eta_overlap in [0, 1]
};

struct ExitDecision {
  uint8_t target_out_depth;     // d_i in [1, 4]
  uint8_t target_kv_depth;      // r_i in [d_i, 4]
  bool escalate_chunk_lock;     // Fast-up hysteresis trigger
};

class DebtAwareChunkRouter {
 public:
  uint8_t DecideChunkDefaultDepth(const ChunkRouterInput& in) const;
  ExitDecision EvaluateTokenExit(uint8_t cur_round,
                                 uint8_t chunk_default_depth,
                                 float token_gate_prob,
                                 float token_margin_proxy,
                                 const ChunkRouterInput& ctx);
};

}  // namespace heteroloop::control
```

---

## §4 Method 2：Dependency-Aware KV Recovery 与需求驱动因果栅栏 `[Proposed V1.0 Design]`

### 4.1 Best-Available Reuse 与 Exact/Approx 版本分离

未来 Query 在第 $r$ 轮访问历史 Token $i$（所属物理层 $l \in [0, 23]$）时，读取经由版本元数据解析得到的最近可用轮次 KV：
$$\widetilde{K}_{i,l}^{(r)}(t) = K_{i,l}^{(\min(r, c_i(t)))}, \qquad \widetilde{V}_{i,l}^{(r)}(t) = V_{i,l}^{(\min(r, c_i(t)))}$$

但基于 `E1.2` 与 `E3.2` 的实证教训（在旧近似历史下计算出的深轮 KV 虽然深度标签为 $R4$，却不等于真实 Exact $R4$ 轨迹），V1.0 为每个连续 **Span（逻辑连续区间 `[token_begin, token_end)`，最小对齐粒度 $\Delta S = 4$ 或 $8$ tokens）** 维护严格语义版本标签：

```cpp
namespace heteroloop::memory {

enum class ApproxQualityClass : uint8_t {
  EXACT_PREFIX = 0,       // All causal dependencies satisfied with exact_dependency == true
  BOUNDED_WINDOW = 1,     // Computed over calibrated lag <= max_allowed_lag
  REUSE_APPROX = 2        // Shallow reuse only or stale dependencies
};

struct SpanKVVersion {
  uint32_t token_begin;
  uint32_t token_end;
  uint8_t  completed_depth;       // c(t) in [1, K]
  uint8_t  target_depth;          // r in [c(t), K]
  bool     exact_dependency;      // True iff causal closure <= token_begin was exact
  ApproxQualityClass quality_class;
  uint64_t prefix_epoch;          // Invalidated on prefix mutation / re-backfill
  uint64_t commit_seq;            // Release-acquire monotonic publication seq
};

}  // namespace heteroloop::memory
```

### 4.2 KV Debt Queue 任务定义与生命周期状态机

系统不再以零散单 Token 入队，而是将相同 `(d_i, r_i, stage_barrier_class)` 的相邻早退位置自动归并（Coalesce）为 **连续 Recovery Span Job**：

- `Span` 目标长度 $W_{\text{span}} \in [4, 16]$；过长 Span（如 Chunk `16`）在执行平面自动切分为满足 QoS 上限的微批次 `Dispatch Batch` ($B \in \{1, 2, 4\}$)。
- 每个 Job 记录：`job_id`, `token_begin`, `token_end`, `current_depth (c)`, `target_depth (r)`, `min_dep_end`（因果前驱依赖边界）, `resume_hidden_handle`, `expected_gain`, `barrier_deadline_ms`, `status`。

```mermaid
stateDiagram-v2
  [*] --> REGISTERED : Early exit (d_i < r_i)
  REGISTERED --> REUSE_DORMANT : Stage stays shallow or Gate=SafeReuse
  REGISTERED --> READY_COALESCED : Coalesced into Span & deps ready
  REUSE_DORMANT --> READY_COALESCED : Stage upshift / Future deep-loop demand rises
  READY_COALESCED --> DISPATCHED_GPU : Scheduler admits Batch B on Adreno
  READY_COALESCED --> DISPATCHED_HTP : HTP affinity selected (small batch / GPU contention)
  DISPATCHED_GPU --> READY_COALESCED : Preempted at Batch boundary (QoS=RED/URGENT)
  DISPATCHED_GPU --> COMPLETED_EXACT : Exact deps met + staging committed
  DISPATCHED_GPU --> COMPLETED_APPROX : Approx deps used under BOUNDED_APPROX
  DISPATCHED_HTP --> COMPLETED_EXACT : Same-backend exact completion
  READY_COALESCED --> CANCELLED_REUSED : Request ended or target_depth downgraded <= c_i
  COMPLETED_APPROX --> READY_COALESCED : Upgraded to STRICT_RECOVERY (upgrade repair)
  COMPLETED_EXACT --> [*]
  CANCELLED_REUSED --> [*]
```

> **关键设计**：`DISPATCHED_GPU` 不假设硬件内核可中途抢占，而只允许在 **一个已提交 Dispatch Batch 完成后、下一个 Batch 下发前** 暂停回退至 `READY_COALESCED`，从而零开销避免 GPU 半成品状态丢弃。

### 4.3 Demand-Driven Causal Barrier（取代固定 Lag=4）

在 Decode 引擎准备为第 $t$ 个 Token 执行第 $r > 1$ 轮前，查询当前阶段与 `Joint Gate v2` 决定的 **Safety Level**，并执行确定性检查：

| Barrier 模式 | 触发条件 | 放行条件（读前检验） | 未就绪时动作（确定性 Fallback） |
| :--- | :--- | :--- | :--- |
| **`STRICT_RECOVERY`** | `Planning` / `Result Reasoning` / `Joint Gate v2` 命中高检索风险（远距 Attention Guard 或高 R1 熵） | 所有历史 Span $[0, t)$ 满足 `completed_depth >= r` 且 `exact_dependency == true` | 1) 暂停新 Decode，切为 **HTP-Direct Urgent Catch-up** 或等待 GPU In-Flight Batch 完成（超时预算 $T_{\text{wait\_cap}} = 120\text{ ms}$）；<br>2) 触发 **Tool-Wait 预补齐** 在 `Tool-Wait` 期间提前消化 Debt |
| **`BOUNDED_APPROX`** | 常规推理 / 过渡段落 / 工具参数组装（非高危检索） | 历史前缀 $[0, t - L_{\text{slack}})$ 满足 `completed_depth >= r`（校准滑窗松弛 $L_{\text{slack}} \le 4$ 且最近未提交 Span 必须满足连续依赖） | 若缺失积压超过 `max_debt_loops`（默认 `16` Token-Loop 单元），阻塞 `<= 40 ms` 追平关键 Span；否则允许使用 `Best-Available Reuse` 放行并标记后续 Span 为 `BOUNDED_WINDOW` |
| **`BEST_AVAILABLE`** | `Trace A` 类已确认安全低风险请求（`Joint Gate v2` 双轴放行，如摘要/模板输出） | 仅要求 `completed_depth >= 1` 且 `prefix_epoch` 一致 | 零阻塞直接复用最近可用轮次 KV；原债务降级为 `REUSE_DORMANT` 并释放 Hidden State 引用 |

### 4.4 Causal Closure Aware Admission（防依赖链阻塞）

为避免出现 `E3.2` 中"只选中 25% 离散位置却导致 96.5%–98.1% 闭包重算"的陷阱，调度器对任意待补齐 Span $S = [b, e)$：
1. **左向左优先闭合（Left-to-Right Monotonic Closure）**：严格要求任意 `Exact` 补齐任务必须按逻辑索引前缀单调推进（`min_unrepaired_token` 优先），绝不跨过前方未补齐且处于 `STRICT` 模式的前缀空洞去孤立补齐尾部 Token。
2. **仅补齐不低于下一阶段基线需求的轮次**：例如若当前处于 `Tool Call` 且已确定即将进入 `Result Reasoning (R4)`，利用 `Tool-Wait` 窗口优先清理最旧的未补齐连续前沿前缀（`R1 -> R4`），把 `E5.1` 验证的 `Tool-Wait 0.00 ms` 恢复延迟转化为端侧真实收益。

---

## §5 Method 3：Resource-Aware Two-Timescale Scheduler 与 QoS 控制面 `[Proposed V1.0 Design]`

### 5.1 系统 SLO 优化目标（V1.0 经验闭环）

V1.0 采用 **受控体验 SLO 约束下的完成时间与能效最小化**，在无公开硬件 DRAM 带宽计数器前提下，以 **Foreground Frame-Time Probe + HTP Step Latency Inflation** 作为共享内存带宽竞争的一等实测代理：
$$\min_{\pi} \;\; \mathbb{E}[T_{\text{agent}}(\pi)] + \alpha \, \mathbb{E}[E_{\text{device}}(\pi)]$$
$$\text{s.t.} \quad Q(\pi) \ge Q_{\min}, \quad \text{FrameP99}_{\text{fg}}(\pi) \le D_{\text{fg}}, \quad \text{JankRate}_{\text{fg}}(\pi) \le J_{\max}, \quad M_{\text{peak}}(\pi) \le M_{\max}$$

其中真机暂定默认安全红线（`PLK110` `90Hz/60Hz` 前台基线）：
- 浏览器滑动 (`90Hz` 实测 `idle p99 = 11.07 ms`)：$D_{\text{fg\_scroll}} \le 22.14\text{ ms}$（最多允许 `1` 帧间隔翻倍，严禁 `B=8` 的 `66.43 ms`）；
- `60 FPS WebGL` 渲染（`idle p99 = 22.15 ms`）：$D_{\text{fg\_render}} \le 33.21\text{ ms}$（严禁 `B=8` 的 `88.57 ms`）；
- `MemAvailable` 安全底线：常驻运行期维持 `MemAvailable >= 1,536 MiB`，防止 Android 后台杀进程。

### 5.2 两时间尺度调度架构（Fast Per-Step vs Epoch Admission）

| 调度层级 | 触发周期 | 职责与执行逻辑 | 计算开销预算 |
| :--- | :--- | :--- | :--- |
| **Fast Loop（Per-Token / Per-Chunk）** | 每次 Decode Step（或每 $W_{\text{chunk}}=16$ tokens） | 1) 执行 Chunk Router 与 Token Safety Guard，决定本次 $d_i$；<br>2) 在进入第 $r > 1$ 轮前检查 §4.3 `Causal Barrier`；<br>3) 将早退区间登记或追加至当前可合并 `Span` 队列 | `< 0.5 ms`（纯 CPU 标量 + 原子检查） |
| **Epoch Loop（Async Admission & Placement）** | 每 `20 ms` 定时唤醒 **或** 事件触发（进入 `Tool-Wait` / QoS 等级跳变 / HTP Step 异常膨胀） | 1) 更新四档 `QoS Tier`；<br>2) 从 `Debt Queue` 选择效用最大的合法批次 $(S^*, B^*, e^*)$；<br>3) 执行 HTP/GPU 双向亲和性路由与背压节流 | `< 1.0 ms`（仅在 Coordinator 线程执行） |

### 5.3 Foreground QoS Monitor 四档状态机与滞回节流

`Resource Monitor` 综合采集：SurfaceFlinger/Choreographer 帧耗时（或前后台可见窗口探测）、最近 5 次 `HTP` 实际单步耗时相对 `L`-calibrated 基线的膨胀率 $\rho_{\text{htp}} = T_{\text{htp}}^{\text{obs}} / T_{\text{htp}}^{\text{base}}(L)$、以及系统温控状态 `Thermal Status`：

| QoS Tier | 进入条件（满足任一） | 回退解锁条件（带 `250 ms` 防抖冷却窗） | 允许的 GPU Backfill 策略 |
| :--- | :--- | :--- | :--- |
| **`GREEN`**（无前台竞争/空闲） | 无活跃触控/高帧率前景窗口 **且** $\rho_{\text{htp}} < 1.12$ **且** `Thermal < 3` | — | 允许 $B \in \{4, 8\}$（仅当队列 $\ge 8$ 且确认屏幕非高频交互时启用 `B=8`）；积极消化 Debt |
| **`YELLOW`**（轻度前景活动） | 前台可见稳态绘制 **或** $1.12 \le \rho_{\text{htp}} < 1.25$ **或** `Thermal == 3`（如 `PLK110` 常态 `NSP 49°C`） | 连续 `250 ms` $\rho_{\text{htp}} < 1.10$ 且前景 `p95` 正常 | 锁定 **$B \in \{1, 2, 4\}$**，优先 $B=4$ 摊销权重；每次 GPU Batch 后插值 `cooldown_gap = 8–15 ms` |
| **`RED`**（明确 UI 卡顿/内存带宽挤兑） | 前台发生连续掉帧（`Scroll p95 >= 22.14 ms` 或 `WebGL p95 >= 33.21 ms`）**或** $\rho_{\text{htp}} \ge 1.25$ | 连续 `400 ms` 前台帧恢复基线（基于 `E4.2` 实测 `100–600 ms` 恢复规律） | **立即暂停一切非紧急 GPU Backfill（`Pause/Defer`）**；仅允许 `Tool-Wait` 无 HTP 竞争窗口以 $B \le 2$ 慢速执行或切交 `HTP` 自修 |
| **`URGENT`**（严重热降频或 OOM 预警） | `Thermal >= 4` **或** `MemAvailable < 1,536 MiB` | 系统温度回落 / 内存回收释放超出 `2,048 MiB` | **禁止 GPU 协同并发，必要时释放 GPU Prefix Mirror（仅保留 HTP 单后端保底运行）**，强制缩减 `target_kv_depth` 到可用最小安全深度 |

### 5.4 Bidirectional Device Affinity（四动作路由决策）

针对待补齐 Span 集合，Epoch 调度器不在"总是去 GPU"上写死，而是根据成本模型计算四个动作的边际效用：

$$U(\mathcal{S}, e, B) = \widehat{G}_{\text{quality}}(\mathcal{S}) - \lambda_{\text{bw}} \widehat{M}_{\text{dram}}(\mathcal{S}, e, B) - \mu_{\text{lat}} \widehat{T}_{\text{stall}}(\mathcal{S}, e, B) - \nu_{\text{fg}} \widehat{I}_{\text{fg}}(\text{QoS}, e, B)$$

| 路由动作 | 触发时机（典型工作区） | 物理行为 |
| :--- | :--- | :--- |
| **`GPU_BACKFILL` (`Adreno 840`)** | 队列积累连续可合批 Span（$|\mathcal{S}| \ge 4$），且 `QoS ∈ {GREEN, YELLOW}`，HTP 正在关键路径 Decode | 由 Thread 3 以 $B \in \{2,4\}$（Idle 时最高 `8`）批量计算剩余 Loop 并通过 Staging 写回；延迟与 HTP 并行掩盖 |
| **`HTP_REPAIR` (`Hexagon v81`)** | 1) 前台正在做 GPU 密集渲染 (`QoS == RED` 检测到 GPU 抢占) 而 HTP 处于 `Tool-Wait`；<br>2) 散落小尾巴 $|\mathcal{S}| \le 2$ 且立即被 `STRICT Barrier` 需要（省去跨设备 Staging/同步开销）；<br>3) `URGENT` 单后端回退 | 通过 Thread 2 (`HTP Owner`) 在 Decode 间隙或 `Tool-Wait` 原地跑完剩余 Loop，**零跨设备数据迁移** |
| **`DEFER_HOLD`** | 当前阶段 `BOUNDED_APPROX` 可容忍，且 `QoS == RED` 或预测未来即将进入 `Tool-Wait` | 维持 Hidden State 于池中，暂不动用带宽，等待 `100–600 ms` 前景窗口平稳期或 `Tool-Wait` 统一清偿 |
| **`DROP_TO_REUSE`** | 1) Request 已结束或后续确定无深轮需求 (`STAGE_FINAL_RESPONSE` 低风险完成)；<br>2) 内存告警下淘汰低优先级非 `STRICT` 债务 | 标记 `c_i` 为最终可用深度，销毁/复用对应的 Hidden State Slot，永久消去计算量 |

---

## §6 `SM8850` 内存账本与 Memory & Data Plane 详细设计 `[Proposed V1.0 Design + Verified Baselines]`

### 6.1 `PLK110` (`15 GiB`) 内存占用预算表

基于 `Ouro-1.4B Q4_0`（`746.26 MiB` HTP 图权重，`192 KiB/tok/round` FP16 KV 估计）及已验证非对称传输规则构建 V1.0 硬内存上限（目标上下文 $L_{\max} = 8192$）：

| 内存区域 | `Ouro-1.4B` 估算峰值（$L=8192, K=4$） | 生命周期与分配策略 | 归属平面 |
| :--- | :--- | :--- | :--- |
| **HTP Resident Graph & Weights** | `~746–820 MiB`（含上下文图与 VTCM staging） | 进程初始化加载，常驻 `ION / rpcmem` | Weight Manager (`HTP`) |
| **GPU OpenCL Weights + Kernel Cache** | `~780–900 MiB`（Q4/FP16 解包视图 + 图工作区） | 按需激活；`URGENT` 内存危机下允许释放动态工作区缓存（保留 `.cl_cache` 磁盘持久化 `0.12 s` 快恢复） | Weight Manager (`GPU`) |
| **HTP Master Contiguous KV Planes** | 按 $192\text{ KiB/tok/round}$ 估算：单轮 `L=8192` 约 `1.5 GiB`，全 $K=4$ 轮全预分配高达 `~6.0 GiB`；而活跃 `L=2048 × 4` 约 `1.5 GiB` | **禁止全量静态预分配 $6.0\text{ GiB}$**：必须采用分页按需映射——`L=2048` 约 `1.5 GiB`，`L=8192` 按 `256`-tok 页面按需扩展并在 R2+ 按 Stage 懒分配 | KV Plane Manager |
| **GPU Prefix Mirror (`DMA-BUF`)** | 按当前活跃推理长度 `L`：在 `L=2048` 仅增量镜像活跃只读前缀（`< 1.5 GiB`）；`L=8192` 严禁整块盲目全量双倍拷贝 | 通过已验证的 `DMA-BUF` 零拷贝句柄共享（`4.74 GB/s`），仅同步已提交新 Span 前缀 | Asymmetric Transport |
| **Hidden State Pool（可恢复断点池）** | `Ouro-1.4B` hidden dim `d=2048` FP16 = `4 KiB/tok`；`8192` 全保也仅 `~32 MiB`（若存 4 个潜在断点也远低于 `64 MiB`） | **极便宜！** 环形槽位固定预分配 `64 MiB`；一旦 `Span` 完成补齐或转为 `DROP_TO_REUSE`，立即回收槽位 | Hidden State Pool |
| **Staging Writeback Ring Buffer** | `B=4` 单批FP16 KV 仅 `786 KiB`（已实测）；双缓冲固定分配 `16 MiB` | `enqueue` 走 CPU/OpenCL 映射拷贝 (`0.25–0.55 ms`)，绝不走大延迟的逐小包 `DMA-BUF` 映射 (`6.06–16.97 ms`) | Asymmetric Transport |

> **关键内存防护洞见**：上面 `6.0 GiB` 全 `8192 × 4` 双份全驻留会在 `8.0 GiB MemAvailable` 设备上直接逼近 Android LMK 阈值！因此 V1.0 规定：**Contiguous KV Planes 采用 "逻辑连续虚拟索引 + `256`-token 物理页对齐池（Paged-Contiguous Hybrid）"**——在单次 `HTP Attention` 图执行窗口内保证硬件看到的是物理连续基址切片，而 R3/R4 深度平面仅对存在 `target_depth >= 3` 任务的页面实际分配物理内存，节省可观 RAM 峰值。

### 6.2 Contiguous KV Planes 与 Versioned Mask 同步协议

解决此前设计中"有效掩码无法自动让 HTP Attention 读取最近轮 KV"的硬件约束：
1. **读前物化（Materialize-on-Commit / Copy-on-Reuse）**：
   - 在任意 Span $S=[b, e)$ 发生早退 $d_i < r_i$ 并暂时以 `Best-Available` 推进时，HTP 在提交其 $d_i$ 轮 KV 的同时，将对应 KV Slice **同步镜像（或通过指针表重映射）到未计算深轮槽位 $d_i+1 \dots K$ 对应的读取平面**（或若采用 Layer-Round 间接页表仅需更新页指针，无数据拷贝）。
   - 当 GPU 完成某个 Batch 的精确深轮 $r$ KV 计算后：
     - 先通过 **Staging Buffer**（`786 KiB` 仅需 `0.25–0.55 ms`）写入空闲 Shadow/Staging 槽或未激活的物理写回区；
     - 在两次 HTP Graph 提交的间隙（`Single HTP Submission Owner` 协议安全窗口），由 Thread 2 原子切换该 Span 的页表指针 / 覆盖目标平面并递增 `prefix_epoch` 与 `commit_seq`。
   - **收益**：`HTP Attention` 内核**完全无需修改任何算子代码**去解析稀疏位图，始终读取规则、对齐、连续的平面数据，同时彻底杜绝读写撕裂（Tearing）。

### 6.3 非对称数据面选路规则 `[Verified + Extended]`

```cpp
// Verified PLK110 Empirical Breakpoint:
// - Prefix Mirror (Large, Read-Mostly on GPU): DMA-BUF Zero-Copy (4.74 GB/s, 1.57x-2.17x vs Staging)
// - KV Writeback (Small, Frequent GPU -> DRAM/HTP): CPU Staging Copy (B=4 786 KiB: 0.25-0.55 ms vs DMA-BUF 6.06-16.97 ms)
inline TransportMode SelectTransportMode(TransferDirection dir, size_t payload_bytes) {
  if (dir == TransferDirection::HTP_TO_GPU_PREFIX_MIRROR && payload_bytes >= (2u << 20)) {
    return TransportMode::DMABUF_ZERO_COPY;
  }
  return TransportMode::STAGING_COPY;
}
```

---

## §7 端到端时序演练、故障矩阵与 `D1–D9` 审查门控 `[Proposed V1.0 Design]`

### 7.1 混合 Agent 任务端到端执行流（Planning $\to$ Tool Call $\to$ Tool-Wait $\to$ Result Reasoning）

```mermaid
sequenceDiagram
  participant AR as Agent Runtime
  participant CP as Control Plane (Thread 1)
  participant HTP as HTP Owner (Thread 2)
  participant GPU as GPU Worker (Thread 3)
  participant KV as Versioned KV & Debt

  Note over AR,KV: Phase 1: Tool Call (Low-risk boilerplate) & Foreground Scrolling (QoS=YELLOW)
  AR->>CP: stage = TOOL_CALL
  CP->>HTP: Chunk d_default=2 (Debt-Aware Router predicts upcoming Tool-Wait)
  HTP->>KV: Decode Tokens 0..15 at R2 (save 2x loops/tok) & Snapshot Hidden States
  CP->>KV: Coalesce [0..15] R2->R4 into Span Job (READY_COALESCED)
  CP->>GPU: QoS=YELLOW -> Admit B=4 Batch [0..3], [4..7] with 10ms cooldown gap
  GPU-->>KV: Compute R3..R4, Staging writeback (0.3ms) + commit_seq++

  Note over AR,KV: Phase 2: Foreground Scroll Jank Detected (QoS jumps to RED)
  AR->>CP: FG Scroll p95 >= 22.14 ms -> QoS = RED
  CP->>GPU: Pause further Batch admission (Hold [8..15] at Batch boundary)

  Note over AR,KV: Phase 3: Tool-Wait Window Opens (FG idle, HTP idle)
  AR->>CP: stage = TOOL_WAIT (FG pressure relaxes -> QoS=YELLOW/GREEN)
  CP->>GPU: Urgent pre-backfill [8..15] B=4 before Result Reasoning
  GPU-->>KV: Commit Exact R4 (EXACT_PREFIX=true)

  Note over AR,KV: Phase 4: Result Reasoning (STRICT_RECOVERY Causal Barrier)
  AR->>CP: stage = RESULT_REASONING (Joint Gate v2 = High Risk)
  CP->>HTP: Barrier check [0..15] == R4 Exact (PASS, 0 ms stall!)
  HTP->>KV: Decode Reasoning at R4 with full exact history
```

### 7.2 已知故障模式与容错矩阵（Failure & Degradation Matrix）

| 故障 / 退化场景 | 实证前车之鉴 | V1.0 检测触发条件 | 确定性应对机制 |
| :--- | :--- | :--- | :--- |
| **F1: 早退产生不可逆推理错误** | `E1.3` HTP Sync 仍掉 `25.00 pp` | `Token Safety Guard` 检测到低 margin / 高 R1 熵 / `RESULT_REASONING` | 当步立即原地升深至 `R4` + 触发 `2`-token Chunk 锁定上调 |
| **F2: 异步 Lag 破坏关键检索链路** | `E1.3` Lag=4 掉 `68.75 pp`；`E5.1` 跳过补齐 UUID 掉 `84.38 pp` | `STRICT_RECOVERY` 检测到 `completed_depth < r` 或 `exact_dependency == false` | Causal Barrier 阻断深轮 Decode，触发 `Tool-Wait` 预补齐或 `HTP_REPAIR` 超时兜底（`120 ms` 上限） |
| **F3: 前台滑动/渲染掉帧（Jank Spike）** | `E4.2` `B=8` 使 Scroll `p99` 飙至 `66.43 ms` | `FG p95 >= 22.14 ms`（Scroll）或 `>= 33.21 ms`（WebGL）或 $\rho_{\text{htp}} \ge 1.25$ | 升档 `RED`，Batch 边界硬暂停 GPU，等待 `100–600 ms` 恢复或改由空闲期 `HTP_REPAIR` 消化 |
| **F4: DSP 多线程提交响应错序** | `E4` 早期多并发调用暴露竞争 | 架构级编译期约束 | **Single HTP Submission Owner** 唯一所有权，其余线程仅经无锁/互斥环形命令队列投递 |
| **F5: 内存逼近 Android LMK 阈值** | 双份 `8192×4` KV 可达数 GiB | `MemAvailable < 1,536 MiB` 触发 `URGENT` | 1) 淘汰非 `STRICT` 的 `REUSE_DORMANT` 物理页与 Hidden State；2) 降级为单后端 HTP 运行并释放 GPU 工作区 |
| **F6: 突发热降频（Thermal Throttling）** | `PLK110` 连续压力下 `Thermal Status: 3`, `NSP 49.0°C` | `Thermal >= 4` 或连续两轮 HTP 基线漂移超 `35%` | 切入 `URGENT`，停止异构并发抢占总线，仅保留关键路径单核低频/降深保活 |

### 7.3 Design Freeze 审查清单（`D1–D9`）与 Post-Design 实验门控

在启动下一阶段真实系统验证前，需对以下 **9 项核心设计决策（`D1–D9`）** 完成逐项审查与拍板：

- **`[D1]` Single HTP Submission Owner 接口冻结**：确认是否全量切至 Thread 2 独占 FastRPC 提交，Thread 1/3 通过命令队列投递，彻底封死跨线程直接调用 HTP 图。
- **`[D2]` 决策 Chunk vs 提交 Batch 解耦规范**：确认 `W_chunk = 16`（决策窗）、`W_span ∈ [4, 16]`（依赖管理窗）、`B ∈ {1, 2, 4}`（QoS 受限批，仅 `GREEN` 纯空闲开放 `B=8`）。
- **`[D3]` Paged-Contiguous Hybrid 内存页方案**：确认是否采用 `256`-token 物理页按需扩展深轮 KV 平面（规避 `8192×4` 双份全驻留 OOM），还是先针对 `L <= 2048` 上线静态连续平面再于 Stage 2 上页表。
- **`[D4]` Read-Before-Copy 物化 vs 页表重映射**：在不改 HTP Attention 算子的硬约束下，选定在 HTP 提交隙更新页表指针还是原地覆盖最近轮副本（关系到额外写流量估算）。
- **`[D5]` Causal Barrier 超时与降级阈值**：确认 `STRICT_RECOVERY` `120 ms` 超时后是强制 HTP 同步补齐保正确性，还是允许记录超标并报错（系统论文建议 **强制 HTP 补齐保 0 漏判**）。
- **`[D6]` Debt-Aware Router 特征集冻结**：是否完全沿用 `E2.3` 已验证的 `3.6–11.8 ms` CPU 轻量特征集（不引入额外 Neural Router 训练），仅用轻量化线性/规则加权做 V1.0 基线。
- **`[D7]` QoS Monitor 四档代理标定**：确认无硬件带宽计数器下，以 **Foreground Frame Probe + $\rho_{\text{htp}}$ 膨胀率** 作为一等反馈信号（不把 DDR 频点当作带宽）。
- **`[D8]` Bidirectional Affinity 回退规则**：明确当 `QoS == RED` 且 GPU 忙碌时，小尾项直接交由 `HTP_REPAIR` 而非盲等 GPU。
- **`[D9]` Post-Design 实验 Batch `A–D` 准入协议（审查通过后方可执行）**：
  - **Batch A（Execution & Data Plane 单元测试）**：验证 `Single HTP Owner` + `Asymmetric Transport` + `Causal Barrier` 在固定轨迹下 `0` 错序与数值一致。
  - **Batch B（`E5.2` 真机 Tool-Wait & KV Debt 实测）**：在 `PLK110` 实测 `0/400/1000 ms` 与随机提前返回窗口，对比 `Immediate` / `On-demand` / `Periodic` / `Demand-aware`。
  - **Batch C（`E6.1–E6.2` 最小联合调度 2×2 消融）**：在无压力 / 稳态压力 / 突发前景压力下对比 `B0..B5`（严格分离 `Demand-aware` 与 `Resource-aware` 各自收益）。
  - **Batch D（`E6.3` 完整系统 Pareto 与论文闭环制图）**：输出质量—延迟—前台 `p99`/Jank 三维 Pareto 边界，支撑论文撰写。
