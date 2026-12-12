# Android SM8850 / PLK110 platform layer

Status: **Milestone 3 cross-build and real PLK110 diagnostic bring-up verified at capacity 512**. The real weight audit, unit, full-versus-sliced FP16 equivalence, paired Tool-Wait and B0-B5 matrix passed. See [the measured report](PLK110_BRINGUP_REPORT.md), [summary](PLK110_BRINGUP_SUMMARY.json) and full evidence archive. The four-token smoke history is not a 512-token evaluation, and the runner never signs Batch A-D quality/performance acceptance automatically.

The 2026-12-11 extension adds real feature feedback, `--mode generate --max-new-tokens N`, optional `--tool-result-file`, and numeric NSP HAL monitoring. See [the mechanism-wiring report](MECHANISM_WIRING_REPORT.md). Tool text is supplied input; this mode does not execute an external tool or certify task quality.

The KvManager demo exposed NSP peaks above 60 C during unpaced generation even with HAL status 0. The current implementation shares one mandatory `DeviceAdmission` across **all HTP/GPU graph submission paths**, including direct E1/baseline requests, foreground decode and asynchronous/Strict repair. OpenCL initialization's DMA pattern check also uses this gate. Each graph requests a sample whose collection begins after its admission request; missing sensors, stale samples, status outside 0/1 or MemAvailable below 1536 MiB prevent admission. Pause thresholds are NSP 52 C / battery 39.5 C / skin 41 C, with reopening at 45 / 38.5 / 39.5 C and at least 2048 MiB after a pause. The collector wakes on demand, removing the prior generation-only fixed one-second pacing while retaining fresh measurements. Outer host locking, process checks and hard limits remain active. Only the exact user-authorized OEM name `com.oplus.statistics.rom:infer1` is exempt. See [the reproducible demo, configuration contract and baseline timing definitions](PLK110_REPRODUCIBLE_DEMO.md). **This revision awaits device validation because 15002 is offline; previous hardware results do not validate the new pacing.**

## Local cross-build

Use NDK **r27c / 27.2.12479018**, Hexagon SDK **6.7.0.0**, its installed Hexagon tools, and Android arm64 OpenCL 3.0 headers/library. The toolchain validates the NDK revision, selects API 28 / arm64-v8a / c++_shared and enables `GGML_HEXAGON`, `GGML_OPENCL`, Adreno kernels and OpenCL target 300. Android thermal APIs are dynamically resolved so API-28 binaries can run with unknown global status on older releases. The inspected fork builds multiple HTP skeletons; the runner selects architecture 81 with `GGML_HEXAGON_ARCH=81`. `GGML_HEXAGON_HTP_ARCH` is not a supported selector in that fork.

The installed directory used for bring-up is named `6.7.0.0`, but its SDK manifest reports **6.7.0.1**, with Tools **21.0.04**. The toolchain supplies the SDK's Android `PREBUILT_LIB_DIR`, propagates SDK variables through compiler probes and disables OpenMP to avoid an inaccessible device vendor `libomp.so`. The patch also removes literal quotes from DSP ExternalProject arguments. A Linux Hexagon compiler may require a host `libatomic.so.1`; the bring-up extracted this dependency inside the isolated build directory.

Prepare an independent writable llama.cpp fork at `HeteroLoop/third_party/llama.cpp`, based on the reference revision identified in `LLAMA_BRIDGE_VERIFICATION.json`. Apply the **updated** patch once to an unpatched fork; a previously patched Milestone-1 fork needs the old patch reversed in that independent checkout first. Never patch any sibling reference directory.

```powershell
# From HeteroLoop. This checks/applies only to the independently prepared checkout.
git -C third_party/llama.cpp apply --check ../../patches/llama_cpp_heteroloop.patch
git -C third_party/llama.cpp apply ../../patches/llama_cpp_heteroloop.patch
$env:ANDROID_NDK_ROOT = 'C:/Android/ndk/27.2.12479018'
$env:HEXAGON_SDK_ROOT = 'C:/Qualcomm/Hexagon_SDK/6.7.0.0'
$env:HEXAGON_TOOLS_ROOT = 'C:/Qualcomm/Hexagon_SDK/6.7.0.0/tools/HEXAGON_Tools/<installed-version>'
$env:LLAMA_CPP_DIR = "$PWD/third_party/llama.cpp"
$env:OPENCL_INCLUDE_DIR = '<directory containing CL/cl.h>'
$env:OPENCL_LIBRARY = '<Android arm64 libOpenCL.so>'
cmake --preset android-sm8850
cmake --build --preset android-sm8850 --parallel 6 --target heteroloop heteroloop_replay heteroloop_android_cli htp-v81
```

Alternatively use `bash scripts/build_android_sm8850.sh` with the same environment (POSIX paths when using a POSIX CMake). It invokes CMake only. Outputs include **libheteroloop.a**, `heteroloop_replay`, `heteroloop_android_cli`, llama/ggml shared libraries and `libggml-htp-v81.so`. Package these together with the NDK arm64 `libc++_shared.so`, the profile/config/prompt files, and the independently verified GGUF. The vendor OpenCL and FastRPC runtime are provided by the device. Use a runtime library directory with system libraries before incompatible vendor power-HAL variants, following the read-only PLK110 reference. Signing/skel installation permissions and driver-private peaks remain Batch B checks.

## Bindings, ownership and memory

`Sm8850DeviceFactory::CreatePair` constructs lazy adapters. Each model/backend/plane initialization, graph, reset, workspace release and teardown executes on its HTP Owner or GPU Worker thread. Both models read the same GGUF path, validate Ouro geometry through `llama_hl_model_geometry`, and retain independent **Scheme A** weight layouts. All tensors, including embedding/head, are assigned to the selected device buffer type. GPU identification requires Adreno 840; HTP is configured for v81. Each backend receives 96 contiguous FP16 **K/V pairs**, each tensor `[2048, L_cap]`; `L_cap` must be a multiple of 32, between 32 and 2048, because bridge attention pads to 32.

Pass one `PhysicalMemoryLedger` through `RuntimeConfig.physical_memory` and the factory. Actual model/KV/compiled-graph allocation handles are reconciled atomically into it. The 64 MiB hidden ring and CPU-authoritative KV store are also charged. Imported DMA-BUFs use device/inode identities. A failed reconciliation retains the old reservation. Model loading has a conservative 3x-GGUF envelope; workspace and opaque driver allocations initially reserve 512 MiB and 256 MiB **per backend**. Compiled graph buffers consume the workspace envelope, with its unallocated remainder retained; cache eviction stays within that envelope. URGENT fences and releases the GPU graph cache and workspace leases. Driver-private reservations remain conservative envelopes, not measured physical proof.

Live OS `MemAvailable` already excludes resident allocations. `ObserveMemAvailable` therefore checks the live floor and reservation growth since that sample separately from the retained startup reservation ceiling. It does not subtract all resident reservations from live free memory again. `SetAvailable` retains its total-capacity semantics for callers that supply a total admission budget.

Device snapshots contain immutable FP16 copies of the exact read set. Their storage and any DMA mirror are separately charged and released with the last payload alias. The authoritative CPU copy and two backend KV copies are **not deduplicated**: 2K is 1536 MiB per full copy, before weights, temporary snapshots and workspaces. Consequently a real 2K dual-backend run may be refused on an 8 GiB available-memory sample. That refusal is intentional; reducing capacity or implementing a separately validated shared/zero-copy authoritative store is required before admission. Do not replace the actual accounting with the design's ideal single-KV estimate. Snapshot copying is a conservative correctness path; its control-thread copy cost still requires device profiling before latency-budget admission.

`DmaBufHeapTransport` dynamically loads `libcdsprpc.so` (`rpcmem_alloc(25,1,...)`, `rpcmem_to_fd`, `rpcmem_free`), with `/dev/dma_heap/qcom,system` ioctl/mmap fallback. It verifies fd extent and zero pointer offset, uses `DMA_BUF_IOCTL_SYNC` around CPU writes, and preserves the allocating library until buffers die. The patched OpenCL FP16-only extension duplicates the fd before KHR import, acquires external ownership, copies imported rows into private contiguous GPU planes, releases ownership and executes `clFinish`. KHR import transfers ownership of the duplicate; the allocator's fd remains valid. See the [Khronos external-memory specification](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/cl_khr_external_memory.html).

The GPU initialization self-check performs pattern readback using the current heap/driver; historical extension listings never set `verified_dmabuf`. Verified prefix payloads >= `dmabuf_threshold_bytes` select this import path. Small payloads and unverified asymmetric paths use FP16 staging. This is **an imported DMA prefix mirror followed by a device copy**, not a claim that the authoritative KV or the weights share one allocation. Writeback stays transaction-local FP16 staging, with backend synchronization and a producer fence before `PublishVisible`; only HtpOwner commits authoritative KV. A forced `dmabuf_only` policy fails when verification fails and explicitly rejects unsupported DMA-only writeback. It never silently changes a forced policy.

`weight_audit` is read-only: no model/driver initialization, allocation, tensor mutation or graph submission. Its JSON reports all four checks: native HTP repack exposure, dual mapping, OpenCL native NPU Q4_0 interpretation, and absence of hidden HTP weight duplication. Unknown or failed evidence selects A. The FP16 prefix extension supplies no native-Q4_0 weight kernel and cannot establish Scheme B. The generic auditor accepts read-only evidence queries for future backend extensions; all four must be known and passing.

## Online probes and frame protocol

`ProcMemReader` reads `MemAvailable` and `Pss/Rss/Private_Dirty` in kB (converted to bytes). Missing/invalid memory is unknown and prevents admission. `ThermalZoneReader` discovers zone `type` names rather than freezing indices, matching skin, battery and all NSP families case-insensitively; roots, per-zone thresholds and raw units are injectable. Default level 1/2/3/4 thresholds are skin 34.5/35/36/43 C, battery 38/39.5/40/40.5 C and NSP 52/55/58/60 C. Level 4 now follows the conservative bring-up stop limits, even when the Android global status remains 0. These are runtime protection settings, not task-quality calibration. Raw sysfs millidegrees are the default, with explicit scaling available for tenths. Severity is the maximum of sensors and Android status.

`ThermalMonitor` samples off the coordinator thread. If sysfs does not expose every configured sensor family, its owned, timeout-bounded `dumpsys thermalservice` child reads only the **current HAL** section. This path works for the authorized shell CLI; ordinary application UIDs may lack dump permissions. Cached/history entries are excluded, snapshots expire after 3 seconds, and missing sensor families keep `probe_known=false`. JSONL logs numeric temperatures, source, status, timestamp and completeness. The child is reaped normally and has a parent-death signal; the host guard recognizes only verified direct children, while startup still requires zero foreign inference processes.

`HtpInflationTracker` supports an independently prepared Android reference via `--htp-baseline profiles/htp_clean_<id>.json`. The [resource scheduling review](RESOURCE_SCHEDULER_REVIEW.md) describes the package identity, timing metric and graph shape keys. The CLI uses up to five matched observations of graph compute time divided by the clean median. Missing, mismatched or stale feedback cannot authorize GREEN. The single-round `Calibrate` API remains available for embedded callers.

`ForegroundFrameProbe` binds a nonblocking UNIX datagram socket and leaves pre-existing files intact. Each packet contains one UTF-8 JSON object up to 4096 bytes. The original v1 packet has five fields.

```json
{"v":1,"monotonic_ms":123456.0,"foreground_active":true,"scroll_p95_ms":11.07,"webgl_p95_ms":22.14}
```

For v2, use [FramePublisher](../src/platform/android/frame_publisher.h) in the instrumented app. It adds `scroll_p99_ms`, `webgl_p99_ms`, `frame_count`, `jank_count` and `jank_threshold_ms` to the packet. Use `--foreground-socket fg.sock` with the isolated phone runner. E4 emits `resource_coverage` for distinct active sampling windows, including how many had usable HTP and frame evidence at the same time. Device socket permissions and real frame acquisition require an instrumented app and separate verification.

The foreground app should derive interval percentiles from its frame callback / renderer instrumentation off the control thread and send at least once per timeout (default 1000 ms). Use `System.nanoTime()/1e6` / `CLOCK_MONOTONIC`, not wall time or BOOTTIME. Nonfinite/negative/out-of-range values, malformed/oversize/version-mismatched packets, future/regressed timestamps and stale data invalidate the probe. Missing/stale UI data yields `probe_known=false` and NaN frame metrics: QoS remains at least YELLOW unless a RED/URGENT condition dominates. `ResourceSample.foreground_timestamp_ms` retains the producer timestamp. No `dumpsys gfxinfo` or shell command occurs in the online loop; gfxinfo is an optional offline validation source only.

`ProbeSamplerThread` is optional. It collects into a synchronized single-slot mailbox at `epoch_ms`; the coordinator drains `TakeLatest` and calls `ObserveResources` itself. The sampler never invokes coordinator methods. The CLI directly samples from the coordinator between blocking inference calls and during Tool-Wait; tighter sampling during a foreground graph requires the mailbox helper.

## Authorized future device runs

**Device runs require authorization.** For the isolated PLK110 bring-up, run `tools/plk110_bringup.py` on `flint-1063` from `/home/yuanyiyan/heteroloop_v1_build/`; its stage/run/inventory/cleanup actions hold the device lock and enforce foreign-process and thermal checks. The examples below show the underlying device-shell CLI syntax after a compatible package has been installed; they do not replace that guarded host launcher. `heteroloop_replay` remains a mock simulation even when built for Android; use `heteroloop_android_cli` for actual graphs.

```sh
cd /data/local/tmp/heteroloop_v1
export LD_LIBRARY_PATH="$PWD/lib:/system/lib64:/vendor/lib64"
export GGML_HEXAGON_LIBHTP_DIR="$PWD/lib"
export ADSP_LIBRARY_PATH="$PWD/lib;/vendor/lib/rfsa/adsp;/dsp"
export GGML_HEXAGON_ARCH=81
export GGML_OPENCL_KERNEL_CACHE_DIR="$PWD/.cl_cache"
./heteroloop_android_cli --model ouro-q4_0.gguf --profile profiles/plk110_sm8850_ouro14_q4.json --experiment custom --config configs/v1_full.json --mode weight_audit --output weight-audit.jsonl
./heteroloop_android_cli --model ouro-q4_0.gguf --profile profiles/plk110_sm8850_ouro14_q4.json --ablation B0 --mode unit --capacity 512 --prompt-file prompts/smoke.txt --output unit.jsonl
# Batch A: repeat capacity 512 / 2048 with exact fixed-history prompts.
./heteroloop_android_cli --model ouro-q4_0.gguf --profile profiles/plk110_sm8850_ouro14_q4.json --ablation B0 --mode e1_equiv --capacity 512 --prompt-file prompts/fixed-512.txt --output e1-l512.jsonl
# Batch B / E4: instrumented foreground producer supplies this datagram socket.
./heteroloop_android_cli --model ouro-q4_0.gguf --profile profiles/plk110_sm8850_ouro14_q4.json --mode e4_qos --capacity 512 --prompt-file prompts/tool.txt --foreground-socket fg.sock --output e4.jsonl
# Batch C / E5.2: default covers measured 0 / 400 / 1000 ms windows.
./heteroloop_android_cli --model ouro-q4_0.gguf --profile profiles/plk110_sm8850_ouro14_q4.json --mode e52_toolwait --capacity 512 --prompt-file prompts/tool.txt --fixed-output-depth 2 --config configs/ablation_on_demand.json --output e52.jsonl
# Batch D / E6 diagnostic matrix: six B arms under the actual foreground source.
./heteroloop_android_cli --model ouro-q4_0.gguf --profile profiles/plk110_sm8850_ouro14_q4.json --mode e6_matrix --capacity 512 --prompt-file prompts/tool.txt --foreground-socket fg.sock --output e6.jsonl
```

Prompt files are ordinary UTF-8 text tokenized with the GGUF vocabulary. Capacity is an upper bound, not automatic prompt padding. Reserve one token of capacity to measure the first output after Tool-Return; full-capacity prompts report that metric as null. `--help` lists all **62** policy flags and the model, input, experiment and timing options. Precedence and validation are shared with replay. Ablation mode rejects JSON/CLI conflicts with the six B-arm feature flags, while `--experiment custom` permits custom policies without a B label. Single-arm defaults and matrix depths are B0 R4 / B1-B5 R2; a matrix rejects shared fixed-depth overrides. The new `baseline` mode compares same-bridge Full R4 against runtime B0, reporting graph, backend, admission and end-to-end timings separately; it is not an independent standard llama_context baseline. Device modes use live telemetry and do not synthesize a claimed Idle/foreground scenario.

| Gate | Runner evidence | Additional acceptance work before advancing |
|---|---|---|
| A: native numerics/guard | `e1_equiv`: native full-R4 versus 1+3, 2+2, 3+1 HTP slices over the same fixed tokens; per-token/round/layer FP16 hashes and direct word comparison | Native context reference, numeric tolerances, logits/hidden equivalence, held-out learned/within-token guard quality at L512/2048. Bitwise equality is a diagnostic, not tolerance calibration. |
| B: hardware/resources | `unit`, `weight_audit`, `e4_qos`: lazy dual backend startup, transfer self-check, transaction fences, resource samples | Match model/build hashes; compare cold/warm `.cl_cache`; verify actual physical/workspace/driver peaks and DMA lifetime under faults; validate socket timestamps/permissions and thermal thresholds; freeze foreground protocol. |
| C: Tool-Wait | `e52_toolwait`: fixed prompt, paired ToolIssued/Returned events, actual paced windows, Strict catch-up and first resumed output | Repeat four timing policies and HTP/GPU controls; pair return-to-first-output, task results, error/truncation, thermal state and energy. |
| D: joint system | `e6_matrix`: six fixed-history diagnostic B arms, effective policies and real resource logs | Run separate matched-quality **free generation** and held-out task scoring; repeat Idle/Steady-FG/Burst-FG, randomized order, adequate sample size and paired confidence intervals. The CLI matrix does not implement or certify that full evaluation protocol. |

Every device run emits `simulation=false` and `acceptance_signed=false`. Host tests and syntax fixtures cannot authorize a batch. No quality, latency, energy, zero-CPU-op or memory-peak improvement is claimed by Milestone 2.
