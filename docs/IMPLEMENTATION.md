# Implementation contracts and admission gates

The detailed design is authoritative when the staged documents disagree. In particular: Strict requires both causal closure and HTP reference numerics; publishing a recovery increments `commit_seq`, while prefix mutation/reset increments `prefix_epoch`. GPU publication does not manufacture HTP reference provenance. V1 uses L<=2048 contiguous planes; 256-token paging is an interface for future expansion, not an enabled 8K allocator. Resource `CRITICAL` in the detailed document is exposed as `QoS::URGENT`; job urgency remains a separate deadline concept.

## Ownership and transaction protocol

`HeteroLoopRuntime` confines control writes to its creating thread. `HtpOwner` holds the process-wide HTP submission lease; initialization, graph execution, native reset and cleanup run on its thread. The backend's virtual execution methods are protected, so callers must use the owner/worker. The graph queue is bounded. One control and one completion slot are reserved independently of graph capacity and carry backpressure. The owner does not execute barrier waits or recursively enqueue its own completion.

The GPU worker has one submitted graph at a time. QoS/cancel flags are checked at every dispatch boundary. RED never admits another GPU graph. URGENT releases GPU workspace on that thread after any active graph finishes. Cancellation releases a hidden input through Live -> Fenced -> Free; device completion, including a confirmed reset fence, is required before a fenced slot can be reused. GPU staging visibility uses release/acquire publication after the backend producer event; a CPU fence alone is never treated as device completion.

`Freeze` captures an immutable snapshot, exact read stamps and target stamps. `CommitRecovery` validates generation, epoch, actual read/target versions, payload shape, all K/V layers and producer visibility before copying. Duplicate, late and partial payloads cannot publish. An unrelated append is accepted if its actual dependencies and target stamps remain unchanged. Source upgrades conservatively invalidate dependent deeper suffixes. A failed device staging transaction never modifies the authoritative plane. The host copy path validates all allocations and extents before its nonthrowing FP16 copies.

`Slot` preserves computed-vs-materialized identity, numeric class, inherited oldest approximation and round gap. `SpanVersion` summarizes only truly computed continuous depth. Strict frontiers advance only over exact HTP slots. Bounded checks both direct holes and inherited approximation; aging a contaminated token does not rehabilitate it. BestAvailable requires same-epoch materialization in explicitly calibrated low-risk phases.

The pure barrier returns Blocked, HtpCatchUp, StrictTimeout or Conflict. At 120 ms Strict escalates to HTP work; it cannot use timeout to bypass validation. Bounded re-evaluates at 40 ms. The caller supplies elapsed monotonic wait and the hard deadline. Catch-up reuses a qualified checkpoint or replays fixed committed token inputs; output streams and tool side effects are not emitted again. Epoch admission polls futures and queues work; graph waiting belongs to explicit foreground/catch-up calls, outside the scalar <0.5 ms / <1 ms control budgets.

## Memory and data plane

Actual full-width KV geometry is `L*4*24*16*(128+128)*2`: 1,536 MiB at 2K, 192 KiB/token/round. The host mock uses 4 half words/layer to exercise the same indexing with small allocations; device configuration sets 4096. Each physical layer/round remains contiguous. The 64 MiB hidden ring stores IEEE FP16 payloads with generation-tagged 4 KiB slots. A source can be copied to deeper planes without pretending those rounds were computed.

The physical ledger reserves before allocation, deduplicates mappings by physical identity, charges fenced memory, and enforces `MemAvailable-reservations>=1536 MiB`. A live runtime connects the memory sample to QoS, GPU cancellation and workspace release. Deployments must account for weights, driver-private copies, graph workspaces and imported buffers using the same physical identities; host mock reservations do not estimate those absent allocations. Full model/driver peaks must be reconciled on-device before admission.

Large verified prefix transfers >=2 MiB select DMA-BUF; small recovery writeback selects staging, including B4's 786,432-byte single-round payload. A missing verified DMA-BUF path selects staging. Transport selection and visibility are implemented here; platform file descriptors, external-memory imports and cache-sync operations are supplied by device bindings. OpenCL INT4 is prohibited for L>=2048. B8 requires an experimental flag, GREEN, and positive idle evidence; GREEN and YELLOW allow B1/B2/B4 (YELLOW incurs explicit resource/cooldown penalties), while RED/URGENT halt new GPU dispatches.

Coordinator recovery lookup uses runtime `context_length` (clamped to the L<=2048 profiled horizon) and `DebtAwareChunkRouter` supports optional R1 early exit on calibrated `TOOL_CALL` steps via `allow_r1_exit` alongside `FINAL_RESPONSE` zero-demand depth matching (`target_kv_depth == target_out_depth`). The `llama.cpp` Ouro bridge (`llama_hl_run`) caches compiled static `ggml_cgraph` topologies and allocations per backend/model/planes fingerprint and clears cached graphs on owner unbind, backend reset, and workspace release.

## Tests and hardware gates

| Contract | Host evidence | Remaining hardware evidence |
|---|---|---|
| T1 native/sliced/recovery | Deterministic FP16 K/V and boundary checks; actual Ouro loader/graph syntax compilation | Fixed-history per-layer native HTP equivalence at L512/2048 for every admitted shape |
| T2 output/history attribution | Separate output depth, numeric provenance and repair counters | Paired generated-output quality, NLL/KL, truncation and model hash |
| T3 read contracts | Strict cross-backend rejection, bounded inherited-window checks, materialization | Calibrate every approximate stage/numeric tolerance |
| T4 concurrency/versioning | Process single owner, concurrent producers, stale generation/epoch/target, duplicate commit, append validity | Driver response ordering and platform fence/cache-sync evidence |
| T5 Agent protocol | Duplicate/stale events, tool-call pairing, early return, 0/400/1000 ms simulations | Real tool return-to-first-output measurements |
| T6 resources/lifetimes | RED boundary preemption, URGENT release, cooldown, FP16 ring, physical accounting | Actual device peaks, thermal/foreground probes and permissions |
| T7 router (host extension) | Future-feature rejection, fast-up/slow-down, protected slots, control budget | Held-out guard calibration and quality admission |
| T8 replay (host extension) | A/B/C × B0..B5 × three loads, JSONL validation, flag overrides | End-to-end free generation and Pareto comparisons |

The detailed document lists T1–T6; T7/T8 name the additional router/replay host coverage requested for this implementation. A host pass does not sign a device gate.

| Review | Delivered review material |
|---|---|
| D1 problem/boundary | 2K FP16 host implementation; explicit hardware/quality limits |
| D2 router | Causal feature contract, J(d), Wchunk16, danger lock and calm8 |
| D3 KV semantics | Closure/numeric split, stamps, invalidation and three barriers |
| D4 debt state machine | Eight states, coalescing <=16, left-to-right frontier, dormant reactivation, aging |
| D5 memory/data | Contiguous allocator, 256-token extension interface, ring, ledger and asymmetric transport |
| D6 heterogeneous QoS | Four tiers, unknown probe handling, 250/400 ms cooldown and batch bounds |
| D7 runtime | Single owner, reserved channels, generations, exception-safe startup and no cyclic barrier wait |
| D8 evidence alignment | Source-cited profile; historical values separated from proposed policy and simulation |
| D9 full acceptance | Host build/tests and bridge compile record; device batches remain pending |

Batch A still requires real HTP numerical/guard validation. Batch B still requires backend/transport/residency acceptance. Batch C still requires real E5.2 tool-wait comparisons. Batch D still requires matched-quality end-to-end free generation and foreground measurements. No device or remote/GPU run was performed as part of this work.

## Parameterized ablations

`PolicyConfig` now owns the V1 policy defaults, strict typed JSON loading and complete serialization. `RuntimeConfig.policy` connects it to runtime components; the replay CLI accepts every schema field as a hyphenated flag and supports `--config`. See [the independent design/paper audit](DESIGN_ABLATION_AUDIT.md) for the full traceability matrix and [the preset catalog](../configs/README.md) for controlled runs. The original B0–B5 feature table and 31 tests remain intact.

Causal `closed_slot` and native `strict_slot` are distinct. Cross-backend numeric ancestry propagates through subsequent HTP computation until qualified native replay eliminates it. The default barrier retains native Strict; the calibrated GPU experiment requires explicit configuration and per-read evidence. Disabling monotonic scheduling never disables read/transaction validation.

All policy values, including chunk/span sizes, guard/debt/hysteresis controls, four timing choices, read upgrades, resource thresholds, affinity/batch/epoch/utility controls, transport and graph caching, are logged before replay. Graph-cache removal rebuilds ggml graphs while retaining backend binary-cache behavior. Driver transfer and learned-gate integration remain subject to the deployment limits in the audit.

## Milestone 2: Android SM8850 binding

The [platform implementation and future execution recipe](ANDROID_SM8850.md) supersedes earlier statements that Android collectors and device transfer callbacks were absent. `platform/android/probes.*` implements injectable proc/sysfs readers, Android thermal status, five-observation HTP inflation, bounded nonblocking frame IPC and an optional mailbox sampler. Unknown UI/thermal/HTP evidence cannot produce GREEN; missing memory prevents admission. `runtime/cli_config.*` owns both CLI parsers and all 57 typed policy flags.

`platform/sm8850/` now supplies owner-thread paired model/backend initialization, contiguous 96 FP16 K/V pairs per backend, explicit Scheme A fallback, DMA heap/rpcmem ownership and cache sync, and asymmetric imports. The patch adds an FP16-only OpenCL external-memory prefix-copy extension, not a native NPU Q4_0 weight kernel. A process-local readback/sync check must establish DMA support before use. Forced unsupported paths fail explicitly. GPU writeback remains FP16 transaction staging and only HtpOwner publishes authoritative KV after a producer fence.

One shared physical ledger covers host master KV, the 64 MiB ring, exposed weights/planes/graph buffer identities, immutable snapshot payloads and transient DMA identities. `Reconcile` replaces reservations atomically; failures preserve the old charged leases. Opaque driver allocations retain conservative envelopes pending measured Batch B peaks. Cache allocations fit a reserved workspace envelope; URGENT drains/releases the GPU graph cache and workspace leases. Full-width master + two private mirrors and frozen payloads can exceed actual 2K memory admission; no fictitious aliasing is used to force success. Device snapshot-copy cost requires profiling before the scalar coordinator latency budget is accepted.

Validation: 53 host CTests (the prior 41 plus 12 Android groups); ten bridge/platform/CLI translation units and two additional Android syscall branches compile with all four strict warning flags. Android syscall/OpenCL syntax declarations are explicit host fixtures, not NDK ABI/link evidence. Binaries are cross-build-ready sources **pending actual cross-build and device verification**. `e1_equiv`, `e4_qos`, `e52_toolwait`, `e6_matrix`, `unit` and read-only `weight_audit` dispatch are available; fixed-history CLI diagnostics do not replace matched-quality free generation or sign A-D acceptance. No live device/remote/GPU inference was executed.
