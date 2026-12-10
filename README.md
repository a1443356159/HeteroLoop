# HeteroLoop V1.0

C++17 on-device inference scheduling runtime with a complete Windows/Linux host execution path, deterministic HTP/Adreno backends, a thin Ouro llama.cpp bridge, and reproducible JSONL replay. The host build needs no model, NDK, SDK, network access, or external C++ packages.

The [architecture figure](docs/figures/heteroloop_method_overview.svg), [detailed contracts](docs/HeteroLoop_V1_Detailed_Design.md), and [system design](docs/HETEROLOOP_V1_SYSTEM_DESIGN.md) are the reference documents. [Implementation contracts and verification gates](docs/IMPLEMENTATION.md) explain how the implementation resolves their differences.

## Host build

Windows: CMake 3.21+, Ninja and either MinGW GCC 13+ or MSVC 2022. Run in a compiler-enabled terminal from this directory. Python 3 is optional; it adds two validation tests. MinGW executables link their runtime statically to avoid conflicting C++ DLLs on PATH. Unicode Windows paths are supported.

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

The delivered suite has 28 CTest cases when Python is available: 25 C++ contract cases, one 54-run replay matrix, and two Python validators. Release builds retain all test checks. See [host verification record](docs/HOST_VERIFICATION.md) for the observed run and the separate bridge compilation.

## Replay

```powershell
.\build\host\heteroloop_replay.exe --matrix --output build/host/matrix.jsonl
python tools/validate_replay.py build/host/matrix.jsonl
.\build\host\heteroloop_replay.exe --trace B --ablation B5 --load Burst-FG --output build/host/trace-b.jsonl
.\build\host\heteroloop_replay.exe --trace A --ablation B5 --adaptive-depth 1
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

The B2–B5 matrix freezes the exit table so router behavior does not confound the 2×2 comparison. `adaptive_depth` is enabled by default in the live runtime and can be ablated independently. All six flags can be overridden for a single replay with `--adaptive-depth`, `--demand-admission`, `--resource-admission`, `--hetero-repair`, `--htp-full`, `--profile-only`, each followed by `0` or `1`. `profile_only=1` emits configuration with no execution. Matrix mode rejects overrides to keep the comparison reproducible. Ownership, Strict provenance, RED batch stops and the memory floor apply in every arm.

Replay summaries are **host simulations**, not new measurements of device speed, foreground frames, generated-answer quality, or energy. GPU FP16 results remain `CROSS_BACKEND_FP16`; the Strict trace uses HTP reference catch-up even after GPU recovery. Historical measurements and proposed policy thresholds are stored separately in [the profile](profiles/plk110_sm8850_ouro14_q4.json).

## Module map

| Directory | Responsibility |
|---|---|
| `src/runtime/engine.*`, `session.*` | Three-thread wiring, fixed-token replay, once-only output commit, memory admission and reset |
| `runtime/htp_owner.*` | Process-wide single HTP owner, bounded work/reserved control and completion channels, breaker and generation |
| `runtime/adreno_worker.*` | One GPU graph in flight; batch-boundary pause/cancel; release visibility; workspace reclamation |
| `runtime/kv_store.*` | Contiguous per-layer/per-round FP16 planes, frozen read/target versions, atomic publication, copy-on-reuse |
| `runtime/checkpoint_pool.*`, `memory_ledger.*`, `transport.*` | 64 MiB FP16 hidden ring, fenced leases, physical-identity accounting, asymmetric transfer policy |
| `src/scheduler/` | Causal chunk router, eight-state span debt queue, three read policies, QoS hysteresis and utility admission |
| `src/agent/` | Session/turn/call/revision/time validation, deduplication, early-return detection |
| `src/backends/mock/` | Deterministic math, profile latency, controlled device faults |
| `src/backends/llama_cpp/` | Host-buildable backend interface and optional real bridge adapter |
| `src/telemetry/`, `tools/` | Dependency-free JSON, JSONL emitter, replay, profile/bridge/replay validation |

For embedding, construct `HeteroLoopRuntime` with two backend objects, then call `SubmitAgentEvent`, `AdvanceStep`, `ObserveResources`, and `Tick` from the creating coordinator thread. `EnsureRead` returns a nonblocking barrier decision; at the 120 ms escalation point it performs qualified HTP catch-up. A hard deadline returns `StrictTimeout`, never an approximate Strict pass. `ResetBackend` fences old work, bumps the device generation and invalidates history for fixed-token replay. Only one runtime can own HTP per process.

## llama.cpp integration

`third_party/` contains instructions only. The 463-line [patch](patches/llama_cpp_heteroloop.patch) adds the public `llama-heteroloop.h` bridge, an isolated ggml graph builder, and an Ouro loader/full-R4 reference. It registers the existing `edge_ouro` GGUF architecture, aliases 24 physical weight layers over 96 logical KV layers, and uses the actual post-attention/post-FFN RMS norms and per-loop output norm. The inspected `arloop` loader is a different 0.6B/three-loop model and is not reused as Ouro.

Apply to an **independent, writable fork inside this repository**, based on the inspected fork layout. Do not apply to the read-only reference directories used during this task.

```powershell
git -C third_party/llama.cpp apply --check ../../patches/llama_cpp_heteroloop.patch
git -C third_party/llama.cpp apply ../../patches/llama_cpp_heteroloop.patch
cmake -S . -B build/llama-host -G Ninja -DHETEROLOOP_LLAMA=ON -DLLAMA_CPP_DIR="$PWD/third_party/llama.cpp"
cmake --build build/llama-host --parallel
```

Decode uses `[0,d)` for fused-1..4. Recovery uses normalized loop-boundary hidden input and `[r_begin,r_end)` with `skip_tok_embd=skip_lm_head=true`. The bridge exports K/V slices and optional entropy, margin, gate probability and an R1/L0 far-attention probe. The graph key includes topology-changing fields for a deployment graph cache. Full-vocabulary/far-attention extraction is opt-in and its host reduction cost must be profiled separately.

`MakeLlamaDeviceHooks` accepts a factory that runs on the owner thread. The factory supplies loaded model/backend handles, 96 independent contiguous FP16 K/V plane pairs and an `import_snapshot` callback that freezes the correct prefix. GPU planes are private; recovered slices go through `HtpOwner::Commit`. The factory's reset/release/shutdown callbacks implement driver-specific fences, DMA-BUF import/cache sync, and residency teardown. No Hexagon attention or OpenCL kernels are changed. Native context KV metadata must be updated through the deployment's import/commit binding; the standalone bridge never pretends an external buffer write updates a `llama_context` sequence table.

Compile-only verification against the existing read-only fork:

```powershell
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

This checks patch application without changing the reference, applies to a small temporary fixture under `build/`, and compiles the loader, graph bridge and device adapter against actual fork headers. The default host suite does not require that external folder.

## Android SM8850 cross compilation

Use NDK r27c (`27.2.12479018`), Hexagon SDK `6.7.0.0`, the SDK toolchain, and target OpenCL headers/library. Set these paths to local installations:

```powershell
$env:ANDROID_NDK_ROOT = 'C:/Android/ndk/27.2.12479018'
$env:HEXAGON_SDK_ROOT = 'C:/Qualcomm/Hexagon_SDK/6.7.0.0'
$env:HEXAGON_TOOLS_ROOT = 'C:/Qualcomm/Hexagon_SDK/6.7.0.0/tools/HEXAGON_Tools/<installed-version>'
$env:LLAMA_CPP_DIR = "$PWD/third_party/llama.cpp"
cmake --preset android-sm8850 -DOpenCL_INCLUDE_DIR=<target-opencl-headers> -DOpenCL_LIBRARY=<target-libOpenCL.so>
cmake --build --preset android-sm8850 --parallel
```

The toolchain sets `arm64-v8a`, API 28, `GGML_HEXAGON=ON`, `GGML_OPENCL=ON` and Adreno kernels. The inspected Hexagon CMake builds v81 skeletons. These are cross-compilation instructions; Android compilation and device numerical/performance acceptance remain unexecuted. This repository's verification uses no phone, remote server, or GPU experiment. D1–D9 review and the A–D hardware gates remain explicit in the original design documents.
