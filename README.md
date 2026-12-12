# HeteroLoop V1.0

C++17 on-device inference scheduling runtime with a complete Windows/Linux host execution path, deterministic HTP/Adreno backends, a thin Ouro llama.cpp bridge, and reproducible JSONL replay. The host build needs no model, NDK, SDK, network access, or external C++ packages.

The [architecture figure](docs/figures/heteroloop_method_overview.svg), [detailed contracts](docs/HeteroLoop_V1_Detailed_Design.md), and [system design](docs/HETEROLOOP_V1_SYSTEM_DESIGN.md) are the reference documents. [Implementation contracts and verification gates](docs/IMPLEMENTATION.md) explain how the implementation resolves their differences.

The [latest design cross-check](docs/V1_RUNTIME_CROSSCHECK.md) covers dynamic exit, causal KV repair, resource admission and segmented execution, with [remote verification results](docs/V1_RUNTIME_CHECKS.json). See the [five-stage generation example](docs/V1_IMPLEMENTATION_STATUS.md) and [deferred mechanism experiments](docs/DEFERRED_MECHANISM_EXPERIMENTS.md).

The [multi-turn Agent loop](docs/AGENT_LOOP.md) supports model-selected local tools, protected structured arguments, result prefill and exact-prefix reuse. Both device CLIs expose `--mode agent`. The [paired verification record](docs/AGENT_LOOP_CHECKS.json) separates task answers, tool execution and KV work.

The [CUDA Agent packing checks](docs/CUDA_AGENT_PACKING.md) combine confidence-based token continuation, real tool execution and up to three historical recoveries per AR step. Use `--agent-handoff 1` for a known follow-up that requires exact history. The default keeps native suffix prefill available.

[Partial-loop prefill](docs/CUDA_PARTIAL_PREFILL.md) batches contiguous CUDA checkpoints at a Strict read, including a confidence-triggered continuation of the current token. Use `--strict-batch 32 --max-span-len 32` to allow up to 32 rows or `--strict-batch 1` for the scalar control. Ordinary input prefill uses its own `--prefill-batch` setting.

## Host build

Windows: CMake 3.21+, Ninja and either MinGW GCC 13+ or MSVC 2022. Run in a compiler-enabled terminal from this directory. Python 3 is optional; it adds three validation tests. MinGW executables link their runtime statically to avoid conflicting C++ DLLs on PATH. Unicode Windows paths are supported.

```powershell
cmake --preset host
cmake --build --preset host --parallel 6
ctest --test-dir build/host --output-on-failure --parallel 4
```

For MSVC with Ninja, use a Developer PowerShell and add `-DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl` on the first configure. A build directory must use only one compiler.

Linux/macOS with a C++17 compiler:

```sh
cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/host --parallel
ctest --test-dir build/host --output-on-failure
```

The [resource scheduling review](docs/RESOURCE_SCHEDULER_REVIEW.md) covers frame evidence, HTP inflation, admission budgets and revocation. [Remote verification](docs/RESOURCE_SCHEDULER_CHECKS.json) records the build identities and results. Historical reports retain their original counts.

## CUDA accuracy experiments

[GPU-resident adaptive decode](docs/CUDA_RESIDENT_DECODE.md) keeps the uncommitted CUDA token on the device across loop continuations. The `decode-ablation` suite measures live VRAM checks, native KV publication and device confidence reductions on identical histories. It preserves the safety floors and the distinction between shallow copies and computed rows.

[RTX 4090 decode profiling](docs/CUDA_DECODE_PROFILE.md) compares the native llama.cpp interface, resident and staged Full R4, fixed R2 and confidence-based early exit on the same token histories. The `decode-cold`, `decode-profile`, `decode-controls` and `decode-meter` suites separate graph execution, KV transfers, repeated memory queries and exit decisions.

[Selective lookahead without recursive recovery](docs/CUDA_SELECTED_KV.md) is the CUDA path for dynamic early exit with mixed history. Use `experiments/consumer/selected_r3.json` or `selected_r4.json` to carry scored, possibly noncontiguous H2 rows alongside decode. A deep read accepts a valid same-position fallback without triggering a prefix repair. The `selective` Agent suite and `selective-dedicated` fixed-history suite include a zero-repair control and the earlier Strict policy. `selective-quality` also exercises conservative admission with unknown foreground load.

[Consumer scheduling and recovery budgets](docs/KV_CONSUMER_RUNTIME.md) connects Agent turns, guarded chunks and resource admission through one optional policy. Use `--suite consumer` for the RTX 4090 functional checks or pass `--consumer-config` to a custom live run.

[Predictive KV recovery](docs/KV_LOOKAHEAD.md) uses R2 projections to decide when to fill a history slot alongside CUDA decode. The opt-in `--suite lookahead` checks non-adjacent repairs and adaptive token continuation. Edge dispatch requires a reference-capable secondary backend.

[Consumer-driven KV recovery](docs/KV_DEPENDENCY_RECOVERY.md) supports full dependencies, explicit target positions and different lookback windows per loop. The default remains strict. See the live `AdvanceStep`, `EnsureTargets` and `QueueTargets` contracts and the CUDA `--suite recovery` integration check.

[Single-GPU multi-row recovery](docs/CUDA_MULTI_RECOVERY.md) runs one R1/R2 decode alongside up to three contiguous historical R3/R4 recoveries by default. Use `--suite loop` for eight execution schedules and `--suite packing` for greedy decode with the predictor, queue and Strict drain. Both check restored KV against Full R4 on the same token history. Fixed R2 predictions can differ from Full R4. See also the [earlier single-row results](docs/CUDA_LOOP_BATCHING.md).

[Wide CUDA joint batches](docs/CUDA_WIDE_JOINT.md) allow up to 31 historical rows alongside one decode. With a lookahead consumer, set `--joint-projection native --joint-rows 7 --max-span-len 32` for native ggml projection dispatch. Use `grouped` for the four-column numerical control. The native path permits rounding differences while retaining causal and version checks. The `wide-quality`, `wide-agent` and `wide` suites measure fixed-history quality, dynamic tool-use trajectories and fixed-R2 throughput separately.

The [paired BF16 and Q4 study](docs/OURO_PRECISION.md) checks current-token exit decisions, exact prefix repair, stale suffixes and the cost of catching up on identical token histories. These short controls do not measure free-generation task accuracy.

The [native KV integration](docs/NATIVE_KV.md) shares the llama.cpp Ouro graph and a single set of primary device planes between batched Prefill and sliced Decode. The CUDA Agent CLI defaults to `--prefill-batch 128`. See the [matched throughput and allocation checks](docs/NATIVE_KV_CHECKS.json) and the [earlier baseline and two-slot continuous batching test](docs/CUDA_THROUGHPUT.md).

Run experiments only on the authorized cloud RTX 4090 or an admitted phone. Use Windows for source changes, synchronization and results management.

[Historical KV recovery and invalidation](docs/KV_RECOVERY_DESIGN.md) covers exact prefix targets, safe continuation after a missing-history barrier and the isolated CUDA stale-suffix experiment. The [verification report](docs/KV_RECOVERY_REPORT.md) separates changes to KV, prediction error and measured computation.

The CUDA CLI and Android CLI compile the same experiment driver and use the same runtime, `KvManager`, recovery, version checks and barriers. CUDA uses two logical submission lanes on one explicitly selected GPU; it does not emulate mobile heterogeneous performance. Reference provenance is scoped to the platform, so CUDA results cannot be committed to a Hexagon KV session.

See [CUDA build, E1 recovery and dataset accuracy instructions](docs/CUDA_ACCURACY.md). `--mode accuracy` measures teacher-forced logits error, KL, NLL/perplexity and token accuracy against same-model Full R4; the same mode is available on Android. E1 also compares a fresh R4 output after repairing the prefix. CUDA hardware results are recorded separately from Host tests.

[Current-token dynamic exit](docs/TOKEN_DYNAMIC_EXIT.md) uses `--token-exit-config` to inspect confidence at the candidate round, continue from FP32 hidden when needed, and publish the token and KV once. The opt-in [stage and chunk policy](experiments/token_exit/stage_chunk.json) combines a starting depth for each chunk with per-token escalation and stage-specific recovery limits. Logits thresholds remain uncalibrated. Missing required gate signals continue to R4. The [locality research note](docs/CHUNK_LOCALITY_RESEARCH_NOTE.md) describes the hypotheses to evaluate later.

The opt-in [joint chunk policy](experiments/token_exit/joint_chunk.json) prices a native KV closure and the part of a predicted tool wait that the resource scheduler can use. It sets the first round to check. Each token still has to pass its own confidence guard. [Decision flow and logging](docs/JOINT_CHUNK_ROUTING.md) describes the shared Android and CUDA path and the limits of the cost estimates.

The [segmented recurrence path](docs/SEGMENTED_RECURRENCE.md) supports separate Prelude, Core and Coda states, latent stopping, and per-loop or last-loop KV. Deterministic operator tests use Dory geometry. The device CLI still requires the Ouro llama.cpp bridge.

## Replay

```powershell
.\build\host\heteroloop_replay.exe --matrix --output build/host/matrix.jsonl
python tools/validate_replay.py build/host/matrix.jsonl
.\build\host\heteroloop_replay.exe --trace B --ablation B5 --load Burst-FG --output build/host/trace-b.jsonl
.\build\host\heteroloop_replay.exe --trace A --experiment custom --adaptive-depth 1
```

Trace A is a calibrated low-risk completion with no later deep read. Trace B has shallow tool boilerplate, a 400 ms tool window, and Strict R4 resume. Trace C returns immediately; `RunReplay` also accepts arbitrary early-return windows. Each runs under Idle, Steady-FG and Burst-FG inputs. A request's logical clock resets between simulations; `event_seq` is globally monotonic within its JSONL stream. Backend graph durations come from the profile, while actual host execution exercises queues, transactions, leases and barriers.

| Arm | adaptive_depth | demand_admission | resource_admission | hetero_repair | htp_full |
|---|---:|---:|---:|---:|---:|
| B0 Full R4 | 0 | 0 | 0 | 0 | 1 |
| B1 shallow reuse | 0 | 0 | 0 | 0 | 0 |
| B2 Async Full | 0 | 0 | 0 | 1 | 0 |
| B3 Demand only | 0 | 1 | 0 | 1 | 0 |
| B4 Resource only | 0 | 0 | 1 | 1 | 0 |
| B5 joint | 0 | 1 | 1 | 1 | 0 |

The matrix freezes the exit table to isolate the scheduler comparison. Ablation mode rejects overrides conflicting with its six feature flags. Use `--experiment custom` without a B label for independent feature/routing experiments. Matrix depths are B0 R4 / B1-B5 R2. Ownership, Strict provenance, RED batch stops and mandatory physical admission apply in every arm.

Replay summaries are **host simulations**, not new measurements of device speed, foreground frames, generated-answer quality, or energy. GPU FP16 results remain `CROSS_BACKEND_FP16`; the Strict trace uses HTP reference catch-up even after GPU recovery. Historical measurements and proposed policy thresholds are stored separately in [the profile](profiles/plk110_sm8850_ouro14_q4.json).

## Configured ablations

[The audit](docs/DESIGN_ABLATION_AUDIT.md) maps design mechanisms to their implementation, parameters, tests and remaining device gates. The typed [policy schema](src/runtime/policy_fields.inc) accepts JSON keys and equivalent hyphenated CLI flags for all 63 fields. `--help` prints every field and V1 default. The optional [consumer presets](experiments/consumer) use a separate versioned schema.

```powershell
# Adaptive V1 defaults; CLI overrides JSON regardless of argument order.
.\build\host\heteroloop_replay.exe --experiment custom --config configs/v1_full.json --trace A --chunk-size 8 --output build/host/full.jsonl
# E5 timing: repeat with ablation_on_demand.json / ablation_periodic_lag4.json.
.\build\host\heteroloop_replay.exe --config configs/ablation_immediate.json --trace B --tool-window-ms 400
.\build\host\heteroloop_replay.exe --trace B --timing-policy demand_aware --tool-window-ms 1000
# E6: freeze B0–B5 and apply the same mechanism override to all 54 simulations.
.\build\host\heteroloop_replay.exe --matrix --config configs/ablation_no_coalesce.json --output build/host/uncoalesced.jsonl
# Method 1: turn off token uncertainty filtering while keeping stage/chunk routing.
.\build\host\heteroloop_replay.exe --experiment custom --trace A --adaptive-depth 1 --token-safety-guard 0 --chunk-size 16
# Fixed-depth and synchronous HTP repair controls.
.\build\host\heteroloop_replay.exe --trace B --fixed-output-depth 1 --timing-policy immediate --affinity-mode htp_only
# Data-plane and graph-cache controls (host simulation counters).
.\build\host\heteroloop_replay.exe --ablation B2 --transport-policy staging_only --graph-cache-enabled 0
python tools/validate_configs.py --replay build/host/heteroloop_replay.exe
```

Precedence: V1 defaults → selected `--ablation` arm (B5 by default) → JSON files in order → CLI. JSON booleans are `true/false`; CLI also accepts `0/1`. Invalid names, types, enums, ranges and inconsistent threshold ordering fail before output is opened. The [32 presets](configs/) include a full V1 manifest, B0–B5, fixed R1–R4, four timing policies, chunk sizes, R1, guard/debt/stage/hysteresis/closure/coalescing removals, affinity, B1/B8, transport and cache controls. Presets are partial overrides except `v1_full.json`, which enumerates all fields.

Every replay emits `policy_config` and `feature_flags` before execution, followed by dispatch/commit, token and summary records. Summaries add registered spans, remaining native precision gap, mock graph builds/cache hits and selected transport counts. `simulation=true` remains explicit. With read overrides, legacy `strict_pass` records effective-contract success; `native_strict_pass` and `effective_read_mode` distinguish native HTP Strict from diagnostic approximate reads.

Periodic timing uses token-distance `periodic_lag`; `fixed_lag` is a timing alias. A fixed-lag read diagnostic separately sets `barrier_mode_override=fixed_lag`. Demand-aware uses HTP reference pre-backfill in the strict replay workload. The zero-window trace reports catch-up instead of assuming a known future return time. Four timing policies select eligibility, while resource and read safety still apply. Synthetic safe traces do not provoke every risk threshold; the C++ parameter tests supply independent risky, stale, high-debt and resource-pressure inputs to test those controls.

For embedding, load `PolicyConfig::Load(path)` into `RuntimeConfig.policy`. Supply `RuntimeConfig.telemetry` to emit the effective runtime configuration. Existing `RuntimeConfig.flags`, per-step R1/risk overrides, and legacy `Coordinator(Profile, FeatureFlags)` remain supported. Prefer the new policy entry point; legacy nondefault fields override their corresponding policy fields. `fixed_output_depth=0` uses the existing adaptive/frozen behavior; 1–4 are diagnostic fixed-depth controls, with `htp_full` taking precedence.

`affinity_mode` controls optional repair placement; mandatory native Strict and RED fallback retain HTP; URGENT halts new device submissions. B8 needs both `max_gpu_batch=8` and `allow_b8=true`, GREEN/idle evidence and a profile. `allow_calibrated_gpu_strict=true` additionally needs explicit per-read calibration/cross-backend permission and closed computed dependencies; it does not change numeric provenance. Forced data-plane modes require a deployment transfer callback; unverified DMA-BUF fails explicitly. `graph_cache_enabled=false` rebuilds/frees each ggml graph after synchronization, but does not disable the OpenCL backend's persistent binary cache.

The [audit](docs/DESIGN_ABLATION_AUDIT.md) explicitly marks the caller-supplied guard versus a future within-token R1/continue pipeline, the remaining device acceptance for DMA-BUF bindings, physical residency accounting, learned gate calibration and Android probes. These presets prepare mechanism experiments; they do not supply device-quality results for E1–E6.

## Module map

| Directory | Responsibility |
|---|---|
| `src/runtime/engine.*`, `session.*` | Three-thread wiring, fixed-token replay, once-only output commit, memory admission and reset |
| `runtime/htp_owner.*` | Process-wide single HTP owner, bounded work/reserved control and completion channels, breaker and generation |
| `runtime/adreno_worker.*` | One GPU graph in flight; batch-boundary pause/cancel; release visibility; workspace reclamation |
| `runtime/kv_manager.*`, `kv_planes.*` | Atomic read views, versioned recovery checkpoints, cancellable one-shot transactions, authoritative publication and dense FP16 planes |
| `runtime/checkpoint_pool.*`, `memory_ledger.*`, `transport.*` | 64 MiB FP16 hidden ring, fenced leases, physical-identity accounting, asymmetric transfer policy |
| `src/scheduler/` | Causal chunk router, eight-state span debt queue, three read policies, QoS hysteresis and utility admission |
| `src/agent/` | Session/turn/call/revision/time validation, deduplication, early-return detection |
| `src/backends/mock/` | Deterministic math, profile latency, controlled device faults |
| `src/backends/llama_cpp/` | Host-buildable backend interface and optional real bridge adapter |
| `src/telemetry/`, `tools/` | Dependency-free JSON, JSONL emitter, replay, profile/bridge/replay validation |

For embedding, construct `HeteroLoopRuntime` with two backend objects, then call `SubmitAgentEvent`, `AdvanceStep`, `ObserveResources`, and `Tick` from the creating coordinator thread. `EnsureRead` returns a nonblocking barrier decision; at the 120 ms escalation point it performs qualified HTP catch-up. A hard deadline returns `StrictTimeout`, never an approximate Strict pass. `ResetBackend` fences old work, bumps the device generation and invalidates history for fixed-token replay. Only one runtime can own HTP per process.

## llama.cpp integration

The unified KV interface and asynchronous publication contract are documented in [KV_MANAGER.md](docs/KV_MANAGER.md). Recovery checkpoints carry their originating KV versions; cancellation revokes publication without reclaiming in-flight buffers. `kv_store.h` retains a compatibility alias.

`third_party/` contains instructions only. The [patch](patches/llama_cpp_heteroloop.patch) adds the public `llama-heteroloop.h` bridge, an isolated ggml graph builder, and an Ouro loader/full-R4 reference. It registers the existing `edge_ouro` GGUF architecture, aliases 24 physical weight layers over 96 logical KV layers, and uses the actual post-attention/post-FFN RMS norms and per-loop output norm. The inspected `arloop` loader is a different 0.6B/three-loop model and is not reused as Ouro.

Apply to an **independent, writable fork inside this repository**, based on the inspected fork layout. Do not apply to the read-only reference directories used during this task.

```powershell
git -C third_party/llama.cpp apply --check ../../patches/llama_cpp_heteroloop.patch
git -C third_party/llama.cpp apply ../../patches/llama_cpp_heteroloop.patch
cmake -S . -B build/llama-host -G Ninja -DHETEROLOOP_LLAMA=ON -DLLAMA_CPP_DIR="$PWD/third_party/llama.cpp"
cmake --build build/llama-host --parallel
```

Decode uses `[0,d)` for fused-1..4. Recovery uses normalized loop-boundary hidden input and `[r_begin,r_end)` with `skip_tok_embd=skip_lm_head=true`. The bridge exports K/V slices and optional entropy, margin, gate probability and an R1/L0 far-attention probe. The graph key includes topology-changing fields. `llama_hl_request::graph_cache_enabled` and `LlamaDeviceBindings::graph_cache_enabled` both default to true; either can disable graph reuse. The runtime forwards its policy to decode and recovery requests. Full-vocabulary/far-attention extraction is opt-in and its host reduction cost must be profiled separately.

`MakeLlamaDeviceHooks` accepts a factory that runs on the owner thread. The factory supplies loaded model/backend handles, 96 independent contiguous FP16 K/V plane pairs and an `import_snapshot` callback that freezes the correct prefix. GPU planes are private; recovered slices go through `HtpOwner::Commit`. The factory's reset/release/shutdown callbacks implement driver-specific fences, DMA-BUF import/cache sync, and residency teardown. No Hexagon attention or OpenCL kernels are changed. Native context KV metadata must be updated through the deployment's import/commit binding; the standalone bridge never pretends an external buffer write updates a `llama_context` sequence table.

Compile-only verification against the existing read-only fork:

```powershell
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

This checks patch application without changing the reference, applies to a small temporary fixture under `build/`, and compiles the loader, graph bridge and device adapter against actual fork headers. The default host suite does not require that external folder.

## Android SM8850 platform binding (Milestone 2)

Android online probes, the lazy paired HTP v81 / Adreno 840 factory, physical allocation accounting, rpcmem/DMA-heap transport, fenced FP16 writeback, Scheme-B four-point audit and `heteroloop_android_cli` are implemented. All runners share 62 policy flags through `runtime/cli_config`. The bridge verifier checks **12 translation units plus two Android-only syscall branches** with `-Wall -Wextra -Wpedantic -Werror`.

See [Android build, frame protocol and authorized-future Batch A-D instructions](docs/ANDROID_SM8850.md). Use NDK r27c / Hexagon SDK 6.7.0.0 and target OpenCL with `cmake --preset android-sm8850`, or `bash scripts/build_android_sm8850.sh`. Outputs are `libheteroloop.a`, `heteroloop_replay` and `heteroloop_android_cli`, plus backend libraries/skel. Replay stays a simulation; the device CLI submits actual graphs only when launched on Android.

Actual historical PLK110 runs are recorded in [KV_MANAGER_DEMO_REPORT.md](docs/KV_MANAGER_DEMO_REPORT.md). Current CUDA work and shared runtime changes are described in [CUDA_ACCURACY.md](docs/CUDA_ACCURACY.md); compilation alone does not establish phone driver or numerical acceptance. Scheme A remains the baseline; uncalibrated HTP inflation/missing UI telemetry remain unknown/YELLOW. Immutable snapshots and backend mirrors are charged separately, so 2K admission may fail the real memory floor. Held-out calibration and full matched-quality Agent evaluation remain incomplete.
