# HeteroLoop V1.0 Hyperparameter Architecture & Preliminary Test Report

**Date**: 2026-12-11  
**Baseline Commit**: `033adaa` (`main`, `HeteroLoop` V1 Runtime + Android SM8850 Bring-Up)  
**Evidence Sources**:
- Host Simulation Sweep (`simulation=true`, `144 / 144` runs PASS): [HP_PRELIM_HOST_RESULTS.json](HP_PRELIM_HOST_RESULTS.json) via [run_hp_prelim_sweep.py](../tools/run_hp_prelim_sweep.py)
- Real `PLK110 (SM8850 / Hexagon v81 / Adreno 840)` Sweep (`simulation=false`, `21 / 21` short-prompt arms PASS + 2 earlier 45-token NSP thermal boundary probes): [HP_PRELIM_PLK110_RESULTS.json](HP_PRELIM_PLK110_RESULTS.json)

---

## 1. Three-Tier Hyperparameter Taxonomy (`57 / 57` PolicyConfig Fields)

Every runtime policy parameter in [`src/runtime/policy_fields.inc`](../src/runtime/policy_fields.inc) (`57` typed fields) is assigned to one of three tiers so upcoming **challenge ablation experiments** isolate real algorithmic and system trade-offs without accidentally relaxing safety invariants or conflating hardware-calibrated constants with scheduling knobs.

### 1.1 Tier 1 — Primary Challenge Ablation Axes (`43` Fields across `10` Axes)

The **12 highlighted primary sweep knobs** (marked with ★) form the core challenge matrix for E1–E6 sensitivity experiments; companion switches in each axis provide structural ablations.

| Axis | Knob (`PolicyConfig`) | V1.0 Default | Valid Range / Enum | Physical Role | Challenge Sweep Grid |
|---|---|---:|---|---|---|
| **1. Decision Granularity** | ★ `chunk_size` | `16` | `[1, 2048]` | Window size (`1`=Token, `8/16/32`=Chunk, `2048`=Task/Stage) between depth re-evaluations | `{1, 8, 16, 32, 2048}` |
| | `adaptive_depth` | `true` | `{false, true}` | Enables Method 1 chunk/stage adaptive exit depth | `{false, true}` |
| | ★ `fixed_output_depth` | `0` | `[0, 4]` (`0`=adaptive) | Forces fixed R1–R4 decode depth (overridden only when `htp_full=true`) | `{0, 1, 2, 3, 4}` |
| **2. Router Cost & Hysteresis** | `debt_aware_router` | `true` | `{false, true}` | Penalizes future KV repair debt in router cost $J(d)$ | `{false, true}` |
| | ★ `risk_lambda` | `10.0` | `[0, 1e6]` | Risk penalty weight $\lambda$ in chunk depth selection | `{5, 10, 20}` |
| | `router_debt_scale` | `16.0` | `[0.001, 1e6]` | Normalizes queued recovery debt in $J(d)$ | `{8, 16, 32}` |
| | ★ `hysteresis_calm_window` | `8` | `[0, 2048]` | Consecutive low-risk tokens required before stepping down loop depth | `{0, 4, 8, 16}` |
| | `hysteresis_danger_lock` | `2` | `[0, 2048]` | Minimum chunks locked at elevated depth after danger signal | `{0, 2, 4}` |
| | `stage_prior_enabled` | `true` | `{false, true}` | Locks Planning/Result-Reasoning conservatively to deep output (`R4`) | `{false, true}` |
| **3. Token Guard & R1 Exit** | `token_safety_guard` | `true` | `{false, true}` | Per-token uncertainty / far-attention safety override inside chunks | `{false, true}` |
| | ★ `allow_r1_exit` | `false` | `{false, true}` | Allows R1 early exit in eligible low-risk Tool-Call steps | `{false, true}` |
| | `guard_min_margin` | `0.15` | `[0, 1e6]` | Top-1 vs Top-2 logit margin floor to allow early exit | `{0.05, 0.15, 0.30}` |
| | `guard_max_entropy` | `3.0` | `[0, 100]` | Output logit entropy ceiling to allow early exit | `{2.0, 3.0, 4.5}` |
| | `guard_min_exit_prob` | `0.80` | `[0, 1]` | Cumulative trained exit gate probability floor | `{0.65, 0.80, 0.90}` |
| | `guard_max_far_attn` | `0.60` | `[0, 1]` | Long-range attention mass ceiling before escalating output/KV depth | `{0.40, 0.60, 0.80}` |
| | `feature_max_age` | `16` | `[0, 2048]` | Maximum staleness (tokens) of cached causal features before conservative fallback | `{4, 16, 64}` |
| **4. Demand & Closure (Method 2)** | `demand_admission` | `true` | `{false, true}` | Admits recovery jobs only when future deep demand justifies cost | `{false, true}` |
| | `future_demand_threshold` | `0.50` | `[0, 1]` | Demand threshold above which Final-Response / future stages require R4 KV | `{0.25, 0.50, 0.75}` |
| | `span_coalescing` | `true` | `{false, true}` | Merges contiguous shallow tokens into rule-friendly recovery spans | `{false, true}` |
| | ★ `max_span_len` | `16` | `[1, 2048]` | Maximum contiguous tokens coalesced per debt span (retaining earliest deadline) | `{4, 8, 16}` |
| | `monotonic_closure` | `true` | `{false, true}` | Enforces left-to-right causal closure frontier before deep recovery | `{false, true}` |
| **5. Recovery Timing (E5)** | ★ `timing_policy` | `"demand_aware"` | `demand_aware`, `on_demand`, `immediate`, `periodic` | Controls *when* queued recovery debt becomes eligible for dispatch | all 4 enums |
| | ★ `periodic_lag` | `4` | `[1, 2048]` | Token distance lag before a `periodic` job becomes eligible | `{2, 4, 8}` |
| **6. Barrier & Escalation** | `barrier_mode_override` | `"auto"` | `auto`, `strict`, `bounded`, `best_available`, `fixed_lag` | Overrides `ReadContract` requirement on deep KV reads | `{auto, strict, bounded, best_available, fixed_lag}` |
| | ★ `strict_escalation_ms` | `120.0` | `[0, 1e6]` | Wait budget before routing an unmet Strict read onto HTP urgent catch-up | `{60, 120, 240}` |
| | `bounded_escalation_ms` | `40.0` | `[0, 1e6]` | Wait budget before escalating Bounded reads | `{20, 40, 80}` |
| | `bounded_slack` | `4` | `[0, 2048]` | Allowed token lag / dependency window for Bounded contracts | `{2, 4, 8}` |
| | `bounded_max_debt` | `16` | `[0, 8192]` | Maximum unresolved token-rounds allowed under Bounded reads | `{8, 16, 32}` |
| **7. Batch & Tail Cap (E4)** | ★ `max_gpu_batch` | `4` | `[1, 8]` | Hard GPU dispatch microbatch cap to bound UI tail latency | `{1, 2, 4, 8}` |
| | `allow_b8` | `false` | `{false, true}` | Opt-in gate permitting `B=8` strictly when `GREEN` + idle probe + profile entry | `{false, true}` |
| **8. Affinity & Hybrid Execution** | ★ `affinity_mode` | `"bidirectional"` | `bidirectional`, `gpu_only`, `htp_only` | Constrains optional background recovery hardware placement | all 3 enums |
| | `hetero_repair` | `true` | `{false, true}` | Enables asynchronous GPU Adreno background KV recovery | `{false, true}` |
| | `htp_full` | `false` | `{false, true}` | Forces native HTP Full `R4` (`B0` anchor; takes precedence over `fixed_output_depth`) | `{false, true}` |
| **9. QoS Pacing & Utility** | `resource_admission` | `true` | `{false, true}` | Gates background recovery admission via QoS tier (`GREEN/YELLOW/RED/URGENT`) | `{false, true}` |
| | ★ `yellow_batch_gap_ms` | `10.0` | `[0, 1e6]` | Mandatory inter-batch quiet duty gap injected on Adreno GPU during `YELLOW` | `{0, 5, 10, 20}` |
| | `yellow_gpu_penalty` | `10.0` | `[0, 1e6]` | Coordinator utility penalty for GPU execution during `YELLOW` contention | `{5, 10, 20}` |
| | `yellow_htp_penalty` | `2.0` | `[0, 1e6]` | Coordinator utility penalty for HTP execution during `YELLOW` contention | `{1, 2, 5}` |
| | `epoch_ms` | `20.0` | `[0.001, 1e6]` | Scheduler background epoch period for periodic admission checks | `{10, 20, 40}` |
| | `utility_stall_weight` | `0.1` | `[0, 1e6]` | Weight on exposed resume stall in batch/device utility objective | `{0.05, 0.1, 0.2}` |
| | `utility_cost_scale` | `10.0` | `[0.001, 1e6]` | Scaling constant on hardware profile execution cost in utility objective | `{5, 10, 20}` |
| **10. Data Plane & Graph Cache** | `transport_policy` | `"asymmetric"` | `asymmetric`, `staging_only`, `dmabuf_only` | Selects zero-copy DMA-BUF (`>= threshold`) vs staging writeback path | all 3 enums |
| | `dmabuf_threshold_bytes` | `2097152` | `[0, 1 TiB]` | Byte breakpoint (`2 MiB`) switching from staging copy to DMA-BUF import | `{524288, 2097152, 8388608}` |
| | `graph_cache_enabled` | `true` | `{false, true}` | Reuses compiled `ggml` decode/recovery graphs across identical shapes | `{false, true}` |

---

### 1.2 Tier 2 — Empirically Anchored Hardware & QoS Thresholds (`10` Fields)

Frozen across all algorithm ablations on `PLK110 (SM8850)`; recalibrated only when porting to a new phone/SoC:

| Parameter | Default | Physical / Empirical Anchor | Calibration Note |
|---|---:|---|---|
| `scroll_p95_red_ms` | `22.14` | Foreground UI scroll P95 red-line threshold (~1.33× 16.67 ms 60 FPS frame budget) | Requires active foreground frame probe |
| `webgl_p95_red_ms` | `33.21` | Foreground WebGL/GPU workload P95 red-line threshold (~2× 16.67 ms budget) | Requires active foreground frame probe |
| `rho_htp_yellow` | `1.12` | HTP step-time inflation ratio entering `YELLOW` memory-bandwidth contention | Compares live HTP vs clean baseline |
| `rho_htp_red` | `1.25` | HTP step-time inflation ratio entering `RED` GPU pause | Compares live HTP vs clean baseline |
| `rho_htp_reopen` | `1.10` | Lower hysteresis threshold to recover from `YELLOW/RED` back toward `GREEN` | Prevents oscillation |
| `cooldown_yellow_ms` | `250.0` | Minimum dwell ms before leaving `YELLOW` | Paired with `rho_htp_reopen` |
| `cooldown_red_ms` | `400.0` | Minimum dwell ms before leaving `RED` | Paired with `rho_htp_reopen` |
| `thermal_yellow_level` | `3` | Android HAL `Thermal Status` level triggering `YELLOW` | **Empirical Caveat (§3.5)**: HAL status stayed `0` while SM8850 NSP silicon exceeded `60°C` during continuous `R4` decode; test harness uses direct `max_nsp <= 60.0°C` polling |
| `thermal_red_limit` | `0` | Optional intermediate HAL thermal level (`0` = disabled, jump `3 -> 4`) | Platform sensor dependent |
| `thermal_urgent_level` | `4` | Android HAL `Thermal Status` level forcing `URGENT` GPU stop & workspace release | Hard OS thermal contract |

---

### 1.3 Tier 3 — Hard Safety Invariants & Diagnostic Guards (`4` Fields)

Never relaxed during V1.0 system ablations:

| Parameter | Default | Role & Safety Reason |
|---|---:|---|
| `mem_floor_mib` | `1536` | Hard `MemAvailable` floor (1.5 GiB): below this, QoS enters `URGENT` and PhysicalMemoryLedger blocks new reservations |
| `mem_reopen_mib` | `2048` | Physical RAM hysteresis reopen floor (2.0 GiB) before clearing memory-driven pressure |
| `allow_calibrated_gpu_strict` | `false` | **Strict correctness invariant**: Adreno FP16 never satisfies native HTP `Strict` unless explicitly calibrated & flagged per-read |
| `profile_only` | `false` | Prints effective `PolicyConfig` and hardware profile diagnostics without running inference |

---

## 2. Preliminary Evaluation Part A — Host Simulation (`144 / 144` Runs PASS)

> **Scope Disclaimer**: All numbers in §2 come from [`tools/run_hp_prelim_sweep.py`](../tools/run_hp_prelim_sweep.py) running `build/host/heteroloop_replay.exe` (`simulation=true`). Wait-window, batching, and QoS effects reflect synthetic workloads (`Trace A`=32 low-risk tokens / no deep resume, `Trace B`=16 shallow Tool-Call tokens + 400 ms wait + deep resume, `Trace C`=immediate deep resume) and profile virtual clocks rather than real phone DRAM contention.

### 2.1 Decision Granularity (`Axis 1`, `adaptive_depth=true`, `Idle`, `Traces A & B`)

| Trace | `chunk_size` | Completion (ms) | Resume Stall (ms) | Repair Token-Rounds | Peak / Final Debt | Spans | Graph Builds / Hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A (32 tok)** | `1` | `1339.26` | `0.00` | `0` | `50 / 50` | `2` | `2 / 30` |
| **A (32 tok)** | `8` | `1373.60` | `0.00` | `0` | `48 / 48` | `2` | `2 / 30` |
| **A (32 tok)** | `16` | `1648.32` | `0.00` | `0` | `32 / 32` | `1` | `2 / 30` |
| **A (32 tok)** | `32` | `2197.76` | `0.00` | `0` | `0 / 0` | `0` | `1 / 31` |
| **A (32 tok)** | `2048` | `2197.76` | `0.00` | `0` | `0 / 0` | `0` | `1 / 31` |
| **B (17 tok)** | `1` | `1258.50` | `68.68` | `18` | `18 / 0` | `1` | `3 / 23` |
| **B (17 tok)** | `8` | `1292.84` | `68.68` | `16` | `16 / 0` | `1` | `3 / 22` |
| **B (17 tok)** | `16` | `1567.56` | `68.68` | `0` | `0 / 0` | `0` | `1 / 16` |
| **B (17 tok)** | `32` | `1567.56` | `68.68` | `0` | `0 / 0` | `0` | `1 / 16` |
| **B (17 tok)** | `2048` | `1567.56` | `68.68` | `0` | `0 / 0` | `0` | `1 / 16` |

**Host Finding**: Because `hysteresis_calm_window=8` only permits stepping down at chunk boundaries, `chunk_size=16` waits until position 16 before lowering depth—creating zero shallow tokens on the 16-token Tool-Call phase of Trace B (`1567.56 ms` completion, `0` repair), whereas `chunk_size=8` steps down at token 8 and saves `274.7 ms` (`1292.84 ms`) while keeping span fragmentation at `1`. When `hysteresis_calm_window=0` (Axis 2 `calm_0`), Trace A drops to `1098.88 ms` and Trace B drops to `1287.56 ms` (`32` repair token-rounds, `338.12 ms` stall at `400 ms` wait).

### 2.2 Recovery Timing Policies × Tool-Wait (`Axis 4`, `Trace B` & `A`/`C`, `Idle`)

| Trace | `timing_policy` | Tool-Wait (ms) | `periodic_lag` | Completion (ms) | Resume Stall (ms) | Repair Token-Rounds | Wasted Work | Spans |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | `demand_aware` | `0` | `4` | `1098.88` | `0.00` | `0` | **`0`** | `2` |
| **A** | `on_demand` | `0` | `4` | `1098.88` | `0.00` | `0` | **`0`** | `2` |
| **A** | `periodic` | `0` | `4` | `1715.20` | `0.00` | `64` | **`64`** | `8` |
| **A** | `immediate` | `0` | `4` | `2426.88` | `0.00` | `64` | **`64`** | `32` |
| **B** | `demand_aware` | `0` | `4` | `1287.56` | `738.12` | `32` | **`0`** | `1` |
| **B** | `demand_aware` | `400` | `4` | `1287.56` | `338.12` | `32` | **`0`** | `1` |
| **B** | `demand_aware` | `1000` | `4` | `1618.12` | **`68.68`** | `32` | **`0`** | `1` |
| **B** | `on_demand` | `400` | `4` | `1687.56` | `738.12` | `32` | **`0`** | `1` |
| **B** | `periodic` | `400` | `4` | `1995.72` | `738.12` | `64` | **`32`** | `4` |
| **B** | `immediate` | `400` | `4` | `2351.56` | `738.12` | `64` | **`32`** | `16` |
| **B** | `periodic` | `400` | `2 / 4 / 8` | `2310.06 / 1995.72 / 1918.68` | `738.12` | `62 / 64 / 56` | `30 / 32 / 24` | `1 / 4 / 1` |

**Host Finding**: `demand_aware` is the **only** timing policy that simultaneously eliminates wasted speculative work (`0` wasted token-rounds on Trace A & B) AND hides recovery latency inside Tool-Wait (Trace B resume stall drops `738.12 → 338.12 → 68.68 ms` as Tool-Wait grows `0 → 400 → 1000 ms`).

### 2.3 Closure, Barrier, Pacing & Data Plane Summary (`Axes 3, 5, 6, 7`)

- **Span Coalescing (`Axis 3`, Trace A/B)**: Changing `max_span_len` `16 → 8 → 4 → off` increases debt span fragmentation monotonically (`2 → 4 → 8 → 32` spans on Trace A; `1 → 2 → 4 → 16` on Trace B).
- **Barrier Mode & Strict Escalation (`Axis 5`, Trace B/C)**: `barrier_mode_override=bounded` / `fixed_lag` cuts simulated resume stall on Trace B (`338.12 → 258.12 ms`) by relaxing the Strict HTP frontier, while `strict_escalation_ms` `60 → 120 → 240 ms` scales Trace C stall linearly (`678.12 → 738.12 → 858.12 ms`).
- **Yellow Batch Pacing (`Axis 6`, Trace B `Steady-FG`)**: `yellow_batch_gap_ms` `0 → 5 → 10 → 20 ms` throttles simulated GPU repair completion from `2351.56 → 2431.56 → 2511.56 → 2671.56 ms` (`+160 ms` over 16 GPU batches at `10 ms` gap). Under `Burst-FG` contention, `B2/B4` reduce speculative GPU waste (`32 → 8`) due to `RED` pause boundaries, while `B3/B5` avoid unrequested GPU waste (`0`) across all load levels.
- **Data Plane & Graph Cache (`Axis 7`)**: `transport_policy=dmabuf_only` shifts `32` host mock transfers from staging (`staging=32`) to DMA-BUF (`dmabuf=32`), and `graph_cache_enabled=false` increases Trace B mock graph rebuilds from `3` (`30` hits) to `33` (`0` hits).

---

## 3. Preliminary Evaluation Part B — Real `PLK110 (SM8850)` Hardware (`simulation=false`)

All 21 arms in `hp8_*` executed natively on `PLK110 (127.0.0.1:15002)` using compiled `arm64-v8a` `heteroloop_android_cli` + `Ouro-1.4B Q4_0` (`Hexagon v81 HTP + Adreno 840 OpenCL`, `300` `.clbin` kernels cached) on the 8-token prompt [`prompts/agent_tool_8.txt`](../prompts/agent_tool_8.txt) (`"Book a quiet meeting room tomorrow.\n"`), with inter-run cooldown to `max_nsp <= 36.5°C` and clean device teardown (`REMOVED`, `Thermal Status: 0`, `NO_FOREIGN_PROC`).

### 3.1 HTP Decode Depth & Graph Cache Cost (`R4` vs `R2` vs `no_gcache`, `agent_tool_8.txt`)

| Arm | Effective Depth & Flags | First Token (ms) | Steady Mean (ms/tok) | Wall (ms) | Peak RSS / PSS (MiB) | NSP `start → peak` (°C) |
|---|---|---:|---:|---:|---:|---:|
| `hp8_depth_r1`..`r4` (4 runs) | **`R4`** (`B0`, `htp_full=true`) | `391.80 – 419.89` | **`58.52 – 59.10`** | `1166.11 – 1187.74` | `587.8–606.9 / 572.0–590.8` | `33.6–35.5 → 44.8–50.5` |
| `hp8_arm_b0` | **`R4`** (`B0`, 400 ms wait) | `389.64` | **`58.71`** | `1547.48` | `588.1 / 572.4` | `34.7 → 43.2` |
| `hp8_timing_demand` | **`R2`** (`v1_full`, `gcache=1`) | `388.80` | **`31.74`** (`1.85×` faster) | `1443.57` | `593.9 / 577.7` | `34.7 → 42.8` |
| `hp8_no_gcache` | **`R2`** (`gcache=0`) | `371.79` | **`34.91`** (`+10.0%`) | `1459.51` | `592.9 / 577.0` | `35.1 → 44.8` |

**Hardware Findings**:
1. Dropping from `R4` (`58.71 ms/tok`) to `R2` (`31.74 ms/tok`) delivers a real **`1.85×` (`~46%`) per-token HTP decode speedup** on Hexagon v81.
2. Disabling `graph_cache_enabled` (`hp8_no_gcache`) adds **`+3.17 ms/tok` (`+10.0%`)** steady decode overhead from repeated `ggml` graph reconstruction even at tiny context length.
3. **Config Precedence Finding**: Passing `--ablation B0 --fixed-output-depth X` retains `B0`'s `htp_full=true`, which overrides `fixed_output_depth` back to `R4` (`depths=[4,4,...,4]`). Future fixed-depth sweeps (`R1/R2/R3/R4`) MUST use `--config configs/fixed_r1..r4.json` or `--htp-full false --fixed-output-depth <1..4>`.

### 3.2 Real-Device Timing Policy & Tool-Wait (`e52_toolwait`, `R2`, `agent_tool_8.txt`)

| Arm | `timing_policy` | Tool-Wait (ms) | Strict Prefix `before → after` | Tool-Return → Read Stall (ms) | Tool-Return → 1st Output (ms) | Wall (ms) | Peak NSP (°C) |
|---|---|---:|---|---:|---:|---:|---:|
| `hp8_win_0` | `demand_aware` | `0` | `3 → 4` | `129.286` | `167.488` | `1186.14` | `45.5` |
| `hp8_timing_demand` | `demand_aware` | `400` | **`3 → 8`** | **`0.405`** | **`39.122`** | **`1443.57`** | `42.8` |
| `hp8_win_1000` | `demand_aware` | `1000` | **`3 → 8`** | **`0.366`** | **`39.089`** | `2040.10` | `53.6` |
| `hp8_timing_ondemand` | `on_demand` | `400` | `0 → 0` | `259.674` | `297.619` | `1591.72` | `56.7` |
| `hp8_timing_immediate` | `immediate` | `400` | `7 → 8` | `0.322` | `44.339` | `1531.29` | `43.2` |
| `hp8_timing_periodic` | `periodic` (`lag=4`) | `400` | `4 → 5` | `98.108` | `142.631` | `1537.59` | `42.8` |

**Hardware Findings**: On real `PLK110`, `demand_aware` with a `400 ms` Tool-Wait window completes all remaining deep prefix KV slices (`3 → 8`) behind tool I/O, cutting read stall by **`99.8%` vs `on_demand` (`0.405 ms` vs `259.674 ms`, `641×` reduction)** and `first_output` latency by **`7.6×` (`39.122 ms` vs `297.619 ms`)**. Compared to `immediate` (`wall=1531.29 ms`, `first_output=44.339 ms`), `demand_aware` also saves **`87.7 ms`** total wall time by deferring recovery out of the foreground decode path, and cuts read stall **`242×` vs `periodic lag=4`** (`98.108 ms`, partial prefix `4 → 5`).

### 3.3 Real-Device Runtime Knobs & `B0–B5` Controlled Runs (`400 ms` Tool-Wait, `agent_tool_8.txt`)

| Arm Group | Steady Mean (ms/tok) | Strict Prefix | Read Stall (ms) | 1st Output (ms) | Wall (ms) | Peak NSP (°C) |
|---|---:|---|---:|---:|---:|---:|
| `hp8_no_coalesce` / `batch_b1` / `affinity_htp` / `affinity_gpu` (`R2`) | `31.49 – 31.90` | `3 → 8` | `0.348 – 0.408` | `38.82 – 39.40` | `1432.13 – 1472.24` | `42.8 – 44.4` |
| `hp8_arm_b0` (`htp_full=true`, `R4`) | `58.71` | `8 → 8` | `0.317` | `69.567` | `1547.48` | `43.2` |
| `hp8_arm_b1`..`b5` (`R2`, `probe_known=false -> YELLOW`) | `31.68 – 31.79` | `3 → 8` | `0.314 – 0.418` | `37.64 – 39.36` | `1412.40 – 1444.35` | `43.6 – 56.3` |

*(Interpretation note: In this uncontended 8-token offline CLI run with no live UI socket [`probe_known=false`], `8` tokens are short enough that Tool-Wait `400 ms` HTP Strict catch-up drains `3 → 8` across all `R2` `B1..B5` runs; batching/affinity/QoS differentiation requires long-context `>= 64` token bursts plus live UI contention probes.)*

### 3.4 Empirical SM8850 NSP Thermal Boundary (`45`-Token Stress Probe vs `8`-Token Sweep)

| Run | Prompt Tokens | Effective Depth | Tokens Completed | Steady Mean (ms/tok) | Wall (ms) | NSP `start → peak` (°C) | Battery / Skin / HAL Status | Outcome |
|---|---:|---|---|---:|---:|---|---|---|
| `hp_depth_r1` | `45` (`agent_tool_32.txt`) | `R4` (`htp_full=true`) | `45 / 45` | `59.32` | `5006.36` | `33.2 → 59.4` | `30.0 / 30.8°C / 0` | **PASS** (0.6°C below 60°C cap) |
| `hp_depth_r2` | `45` (`agent_tool_32.txt`) | `R4` (`htp_full=true`) | `16 / 45` | `59.01` | Aborted | `34.3 → 63.7` | `30.0 / 30.9°C / 0` | **Aborted by `60.0°C` NSP Guard** (`rc=143`, `1` truncated line) |

**Critical Hardware Finding**: Continuous `R4` Hexagon v81 inference drives internal NSP die temperature (`nsp*` thermal zones) from `33–34°C` to **`59.4–63.7°C`** within `16–45` tokens (`~1.4–5.0 s`), even while external `skin` stays `30.8–30.9°C`, `battery` stays `30.0°C`, and Android HAL `Thermal Status` remains `0`. Multi-arm challenge experiments on `PLK110` must therefore:
1. Keep `plk110_bringup.py`'s `60.0°C` NSP guard enforced (`cooldown <= 36.5°C` between arms).
2. Gate long-decode (`>= 32` tokens) per-depth experiments cleanly with inter-chunk cooling or short representative windows (`8–24` tokens per burst).
3. In next-phase runtime probes, optionally monitor `nsp*` zones directly in addition to HAL `Thermal Status`.

---

## 4. Recommended V1.0 Operating Point & Challenge Ablation Roadmap

### 4.1 Recommended Default Operating Point (`configs/v1_full.json`)

- **Method 1 (Adaptive Loop Depth)**: `adaptive_depth=true`, `chunk_size=16`, `debt_aware_router=true`, `risk_lambda=10.0`, `router_debt_scale=16.0`, `token_safety_guard=true`, `stage_prior_enabled=true`, `hysteresis_calm_window=8`, `hysteresis_danger_lock=2`, `allow_r1_exit=false` (opt-in `true` for latency-first R1 exploration).
- **Method 2 (Dependency-Aware KV Recovery)**: `demand_admission=true`, `future_demand_threshold=0.50`, `span_coalescing=true`, `max_span_len=16`, `monotonic_closure=true`, `timing_policy="demand_aware"`, `barrier_mode_override="auto"`, `strict_escalation_ms=120.0`.
- **Method 3 (Resource-Aware Hetero Scheduling)**: `resource_admission=true`, `hetero_repair=true`, `affinity_mode="bidirectional"`, `max_gpu_batch=4`, `allow_b8=false`, `yellow_batch_gap_ms=10.0`, `epoch_ms=20.0`, `transport_policy="asymmetric"`, `dmabuf_threshold_bytes=2097152`, `graph_cache_enabled=true`.

### 4.2 Upcoming Challenge Experiments (Exact Recipes)

1. **Challenge C1 — Fixed Depth vs Thermal & Speed Pareto (`PLK110`)**:
   - Use `--config configs/fixed_r1.json` .. `configs/fixed_r4.json` (never `--ablation B0 --fixed-output-depth`) across `8/16/24` token prompts with `cooldown <= 36.5°C`.
2. **Challenge C2 — Decision Granularity (`Token W=1` vs `Chunk W=8/16/32` vs `Task W=2048`)**:
   - Host & calibrated device: `--config configs/ablation_token_level.json` vs `ablation_chunk8.json` vs `v1_full.json` vs `ablation_chunk32.json` vs `ablation_task_level.json`, paired with `hysteresis_calm_window ∈ {0, 4, 8, 16}` (`risk_lambda ∈ {5, 10, 20}` on multi-chunk traces `>= 32` tokens).
3. **Challenge C3 — Timing & Lag Under Variable Tool-Wait**:
   - `--config configs/v1_full.json` vs `ablation_on_demand.json` vs `ablation_immediate.json` vs `ablation_periodic_lag4.json` across `--tool-window-ms 0 / 200 / 400 / 1000`.
4. **Challenge C4 — Tail Latency vs Microbatch & Pacing (`B1/B2/B4/B8` + `yellow_batch_gap_ms`)**:
   - `ablation_b1.json`, `v1_full.json` (`B4`), `ablation_b8_idle.json`, and `--yellow-batch-gap-ms 0 / 5 / 10 / 20` paired with a live UNIX-datagram foreground UI probe (`--foreground-socket`).

### 4.3 Observability Gaps Needed Before Full Device Challenge Claims

| Challenge Axis | Measurable on `PLK110` Today? | Gap Required for Full Hardware Differentiation |
|---|---|---|
| `fixed_output_depth` (`R1..R4`), `htp_full`, `graph_cache_enabled` | **Yes** (measured) | — |
| `timing_policy`, `periodic_lag`, `tool_window_ms` | **Yes** (measured) | Extend trace length (`24–64` tok interleaved / cooled) for `periodic_lag` steady curves |
| `chunk_size`, `hysteresis_*`, `risk_lambda`, `token_safety_guard`, `allow_r1_exit` | Host only | Calibrate real `step.result.features` export (`entropy, margin, exit_prob, far_mass`) in `heteroloop_android_cli.cpp` instead of `valid=false` |
| `max_gpu_batch`, `allow_b8`, `yellow_batch_gap_ms`, `scroll/webgl_p95_red_ms`, `rho_htp_*` | Host only | Attach live UI frame-time UNIX socket (`--foreground-socket`) + calibrated clean HTP baseline + long debt queues (`>= 64` tokens) |
| `transport_policy`, `dmabuf_threshold_bytes` | Mock counters + DMA-BUF probe (`verified=true`) | Wire end-to-end Adreno OpenCL external buffer (`clImportMemoryARM`) latency/bandwidth benchmark under `>= 2 MiB` prefixes |

---

## 5. Complete `57 / 57` Parameter Verification Appendix

- **Tier 1 (43)**: `adaptive_depth`, `affinity_mode`, `allow_b8`, `allow_r1_exit`, `barrier_mode_override`, `bounded_escalation_ms`, `bounded_max_debt`, `bounded_slack`, `chunk_size`, `debt_aware_router`, `demand_admission`, `dmabuf_threshold_bytes`, `epoch_ms`, `feature_max_age`, `fixed_output_depth`, `future_demand_threshold`, `graph_cache_enabled`, `guard_max_entropy`, `guard_max_far_attn`, `guard_min_exit_prob`, `guard_min_margin`, `hetero_repair`, `htp_full`, `hysteresis_calm_window`, `hysteresis_danger_lock`, `max_gpu_batch`, `max_span_len`, `monotonic_closure`, `periodic_lag`, `resource_admission`, `risk_lambda`, `router_debt_scale`, `span_coalescing`, `stage_prior_enabled`, `strict_escalation_ms`, `timing_policy`, `token_safety_guard`, `transport_policy`, `utility_cost_scale`, `utility_stall_weight`, `yellow_batch_gap_ms`, `yellow_gpu_penalty`, `yellow_htp_penalty`.
- **Tier 2 (10)**: `cooldown_red_ms`, `cooldown_yellow_ms`, `rho_htp_red`, `rho_htp_reopen`, `rho_htp_yellow`, `scroll_p95_red_ms`, `thermal_red_limit`, `thermal_urgent_level`, `thermal_yellow_level`, `webgl_p95_red_ms`.
- **Tier 3 (4)**: `allow_calibrated_gpu_strict`, `mem_floor_mib`, `mem_reopen_mib`, `profile_only`.
- **Total**: `43 + 10 + 4 = 57 / 57` fields verified against [`src/runtime/policy_fields.inc`](../src/runtime/policy_fields.inc).
