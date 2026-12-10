# PLK110 Milestone 3 bring-up report

**PASS: the requested real-device diagnostic suite completed on PLK110 / 127.0.0.1:15002 at capacity 512.** Source baseline: `a86648aa60a87ccea3e61a6a3bed9ef55ddd27df`, with the fixes below. All successful device runs returned 0 and emitted `simulation=false`, `acceptance_signed=false`. This is bring-up evidence, not signed quality/performance acceptance.

The UTF-8 smoke prompt is `Hello world.` followed by newline: **4 actual tokens**, with one additional resumed output where applicable. Capacity 512 describes allocated KV capacity; it does not mean a 512-token history was evaluated.

## Isolation and provenance

- Build host: `flint-1063`; every source copy, build, downloaded dependency and output was placed under `/home/yuanyiyan/heteroloop_v1_build/`.
- Phone writes/execution: `/data/local/tmp/heteroloop_v1/` via explicit `adb -s 127.0.0.1:15002`; model identity was checked as `PLK110`.
- The reference llama.cpp was copied with its existing changes, then patched only in the isolated copy. Reference Git HEAD: `17701e48d7fa3b7dac949cb9e5e6d241a382333c`.
- The user explicitly authorized access to the SDK subtree after its location conflicted with the initial isolation rule. It was used read-only through `/home/yuanyiyan/Edge-device-loop-transformer/artifacts/tools/hexagon/6.7.0.0`. Its **manifest says 6.7.0.1**, despite the directory name; Tools are **21.0.04**. No claim of an independently verified 6.7.0.0 manifest is made.
- No other phone/host or GPU workload was contacted. No foreign process was killed. No GPU-compute job was submitted on the build host.
- Each device operation held `device-15002.lock` with nonblocking exclusive `flock`. Each run checked all processes against `llama|ouro|htp|heteroloop|bench|infer|legato|qwen`; monitoring repeated the check while allowing only the owned CLI PID.

## Cross-build

NDK r27c / `27.2.12479018`, API 28, arm64-v8a, shared C++ runtime; CMake 4.5.1 and Ninja 1.13.2 were installed inside the build root. The Hexagon compiler's missing x86-64 `libatomic.so.1` was extracted from Ubuntu `libatomic1` into `host-deps/`, without installing a system package.

Commands below reproduce the successful configuration; the reference copy was prepared with `cp -a` and the patch with `git apply --check` / `git apply`. The patch must have LF line endings when transferred to Linux.

```sh
cd /home/yuanyiyan/heteroloop_v1_build
export ANDROID_NDK_ROOT=/home/yuanyiyan/looped-dit-b16-smoke/android-ndk-r27c
export HEXAGON_SDK_ROOT=/home/yuanyiyan/Edge-device-loop-transformer/artifacts/tools/hexagon/6.7.0.0
export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04
export LD_LIBRARY_PATH=$PWD/host-deps/usr/lib/x86_64-linux-gnu
export PATH=$PWD/build-tools/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
CMAKE=$PWD/build-tools/cmake/data/bin/cmake
$CMAKE -S . -B build/android-sm8850 -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$PWD/build-tools/bin/ninja \
  -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/android_sm8850.cmake \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DHETEROLOOP_LLAMA=ON \
  -DLLAMA_CPP_DIR=$PWD/third_party/llama.cpp \
  -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT \
  -DOpenCL_INCLUDE_DIR=/home/yuanyiyan/ouro-resident-wfd-20261204/OpenCL-Headers \
  -DOpenCL_LIBRARY=/data/A40/edge-loop-staged/yuanyiyan/backend-matrix.GE0P3lKa/libOpenCL.so
$CMAKE --build build/android-sm8850 --parallel 6 \
  --target heteroloop heteroloop_replay heteroloop_android_cli htp-v81
```

All four targets linked successfully. The package included llama/ggml shared libraries, the v81 skeleton and NDK `libc++_shared.so`. The vendor FastRPC/OpenCL runtime stayed device-provided. All **12** staged executable/library/model/prompt hashes matched the host package before cleanup; the full hashes are in the summary and evidence.

GGUF SHA256: `00eecef2dab71d8363fd627bd56dd34d61142eab94f233b45e5a054a2b52ed3a`. It reports `edge_ouro`, 24 physical layers x 4 rounds, 2048 hidden dimensions, 16 KV heads and head dimension 128. The Q4_0 artifact contains 169 Q4_0, 97 F32 and one Q6_K tensor; it is not uniformly Q4_0.

## Fixes made and exercised

1. **SDK configure failure:** supplied Android `PREBUILT_LIB_DIR=android_aarch64` and propagated SDK variables into CMake compiler probes. The SDK used an unquoted empty string in `string(FIND)`.
2. **DSP ExternalProject argument:** removed literal quotes around `toolv21_${V}` in the isolated llama.cpp patch.
3. **NDK Clang failure:** fixed misleading indentation in the read-only weight auditor under `-Werror`.
4. **Device dynamic loader failure:** the first CLI launch resolved OpenMP to inaccessible `/odm/lib64/libomp.so`. Disabled `GGML_OPENMP` for this Android recipe and rebuilt the CPU backend; subsequent device launches succeeded.
5. **Live-memory double accounting:** the first unit attempt loaded both real backends and passed DMA readback, then blocked before inference because live `MemAvailable` was charged against existing resident reservations again. Added a separate live-free-memory observation, retaining the startup reservation ceiling, floor, atomic reconciliation and incremental growth checks. Regression coverage includes the reproduced resident-memory case, exhausted live headroom, failed reconciliation rollback, startup ceiling and urgent floor.
6. **Diagnostic accuracy:** added backend/geometry/weight/KV/DMA/ledger records; E1 now compares the actual FP16 words in addition to logging per-layer hashes. Tool-return-to-read timing now stops before resumed token execution; paired agent events and strict-prefix progress are logged.

`tools/plk110_bringup.py` binds the host, phone, paths, lock, process guard and inclusive thermal limits. Its transfer timeout/incremental sync, signal cleanup, label/config validation and evidence collection support rerunning this suite. Offline boundary/foreign-process checks passed. Failed launch/unit evidence is retained alongside successful runs.

## Stage 1: weight audit

PASS, read-only, **Scheme A**. Native HTP repack exposure, dual mapping and absence of hidden HTP copies are unknown. Native HTP-Q4 interpretation by OpenCL is known false. No model initialization, tensor mutation, driver submission or Scheme B claim was performed by the audit mode.

## Stage 2: unit B0

PASS with four input token steps at real output depth R4 and a resumed output. HTP step times were **448.441 / 59.193 / 58.834 / 58.625 ms**, including the bridge's graph/transfer work. CLI work wall: **894.143 ms**; device telemetry span including backend startup: **4086.238 ms**; supervised launcher/monitor/pull wall: **5.061 s**.

Hexagon reported **v81**, HTP0, 10 threads, 8 HVX, 1 HMX and 8 MiB VTCM; OpenCL identified **QUALCOMM Adreno 840**. Both owner-thread factories initialized and `llama_hl_model_geometry` accepted the loaded model. The `DmaBufHeapTransport` allocation/sync/import/pattern readback returned **verified=true** on this heap/driver. The kernel cache contained **300 `.clbin` files / 8180 KiB** before cleanup. This verifies the tested prefix-import path, not shared quantized weights.

| Ledger component | Observed allocation or retained envelope |
|---|---:|
| HTP weight handles | 839,131,136 bytes (800.258 MiB) |
| OpenCL weight handles | 833,713,152 bytes (795.091 MiB) |
| Each FP16 KV copy, capacity 512 | 402,653,184 bytes (384 MiB) |
| KV copies charged | CPU authority + HTP + OpenCL = 1152 MiB |
| Hidden ring | 64 MiB |
| Workspace envelope | 512 MiB per backend |
| Opaque driver envelope | 256 MiB per backend |
| Unit steady reservation | 4,558,525,440 bytes (4347.349 MiB) |
| Admission/reconciliation peak, including loader envelope | 5,023,087,968 bytes (4790.390 MiB) |

Model/KV handles and compiled workspace buffers reconciled without failure. Workspace envelopes retain unused capacity; actual workspace bytes were not separately exported. **Driver envelopes are not measured driver-private residency.** Procfs samples are separate evidence: unit in-process maximum RSS/PSS **585.027 / 554.682 MiB**; across successful stages, external `smaps_rollup` maxima **607.809 / 577.359 MiB** (matrix). RPC/GPU memory is not equated to process RSS or to the reservation peak.

## Stage 3: E1 equivalence B0

PASS for full HTP bridge R4 versus **1+3, 2+2, 3+1**. Each split compared **1,572,864 FP16 words**, covering 4 tokens x 4 rounds x 24 layers x 4096 K/V words. All three comparisons were directly bitwise equal. The log contains 1536 per-layer hash records across the four passes. Telemetry span **5144.831 ms**; supervised wall **7.752 s**.

This is the native HTP bridge's full-versus-sliced diagnostic. Independent standard `llama_context` numerics/logit validation, learned guard calibration and held-out quality acceptance remain unsigned.

## Stage 4: E5.2 Tool-Wait

Both runs used capacity 512, fixed output depth 2, a requested 400 ms window and `configs/v1_full.json`; the second additionally loaded `configs/ablation_on_demand.json`.

| Policy | Actual wait ms | Strict prefix before/after wait | Return-to-Strict-read ms | Return-to-first-output ms | CLI work wall ms | Strict |
|---|---:|---:|---:|---:|---:|---|
| demand_aware | 403.525 | 1 -> 4 | 0.366 | 36.517 | 1166.667 | PASS |
| on_demand | 400.102 | 0 -> 0 | 126.037 | 160.564 | 1269.712 | PASS |

Supervised walls were **5.753 / 8.370 s**; telemetry spans including initialization **4253.861 / 4627.949 ms**. The strict-prefix advance is evidence of real recovery overlapping the wait; on-demand left recovery to Tool-Return. These are single sequential observations, not a statistically established speedup or an attribution of recovery to GPU compute.

## Stage 5: E6 diagnostic matrix

PASS: all six arms B0 through B5 ran sequentially in one real device process, each over the same four-token history. B0 used R4; the runner's documented diagnostic R2 exit applied to B1-B5. Every arm passed the final Strict barrier and produced the resumed output.

| Arm | CLI work wall ms | Return-to-Strict-read ms | Return-to-first-output ms | Result |
|---|---:|---:|---:|---|
| B0 | 1276.288 | 0.364 | 66.192 | PASS |
| B1 | 1103.155 | 0.319 | 36.162 | PASS |
| B2 | 1076.150 | 0.357 | 36.787 | PASS |
| B3 | 1099.895 | 0.364 | 36.547 | PASS |
| B4 | 1111.048 | 0.367 | 36.459 | PASS |
| B5 | 1072.855 | 0.404 | 36.575 | PASS |

Total matrix telemetry span **50.391 s**, supervised wall **52.484 s**. Per-arm work walls exclude model/backend initialization; the larger total includes repeated initialization. No foreground producer was supplied: `probe_known=false`, `rho_htp=null`, QoS YELLOW. This matrix does not certify foreground QoS, free-generation quality, energy or a calibrated cross-backend Strict path.

## Thermal and cleanup proof

Temperature values below are battery/skin/max-NSP in Celsius, taken from current HAL data in `dumpsys thermalservice`; global Thermal Status was **0 throughout**. Monitoring requested a two-second cadence, with actual intervals including ADB/probe latency; peaks are **sampled peaks**, not continuous maxima.

| Successful stage | Start B/S/N | Sampled peak B/S/N | End B/S/N |
|---|---|---|---|
| weight_audit | 30.700/30.172/34.300 | 30.700/30.172/34.300 | 30.700/30.172/34.300 |
| unit-final | 30.900/30.426/34.700 | 31.000/30.447/40.100 | 31.000/30.447/39.300 |
| e1_equiv | 31.000/30.453/37.800 | 31.000/30.762/44.800 | 31.000/30.762/38.600 |
| e52-demand-aware | 31.000/30.697/34.700 | 31.000/30.716/42.400 | 31.000/30.716/38.200 |
| e52-on-demand | 31.000/30.720/37.800 | 31.000/30.969/41.700 | 31.000/30.969/37.800 |
| e6_matrix | 31.000/30.979/37.000 | 31.200/31.677/47.500 | 31.200/31.591/39.300 |

Whole-session initial: **30.8 / 29.849 / 33.6 C**. Sampled peak, including setup/failures/cleanup: **31.3 / 31.677 / 47.5 C**. Cleanup final: **31.3 / 30.846 / 35.1 C**, status 0, MemAvailable **8,017,380 KiB**. No threshold breach occurred.

All self processes exited normally after each invocation; final full `ps` matched zero inference processes. **No self or foreign process was killed.** The entire phone directory, including model, binaries, outputs and cache, was removed; `test ! -e` returned `REMOVED`. The empty lock inode was retained to avoid unlink races; a final nonblocking exclusive acquisition succeeded, proving release. Build/evidence artifacts remain only in the isolated host directory and this repository.

## Windows verification and evidence

The requested commands passed on the final C++ sources:

```powershell
cmake --build --preset host --parallel 6
ctest --test-dir build/host --output-on-failure --parallel 4
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

**53/53 CTests passed**, including the memory regression. Bridge verification: **10 translation units + 2 Android-only branch checks**. The compile-only bridge JSON continues to describe that host check; it is not substituted for this device evidence.

[Machine-readable summary](PLK110_BRINGUP_SUMMARY.json) and [full device/build evidence archive](PLK110_BRINGUP_EVIDENCE.tar.gz). Archive SHA256: `6f83380ba8e1cf2c4a546e5486223cc40b97b59b4a13c1920d9010bd5b2e1fba`. The archive contains full console/JSONL logs, preflight/monitor/final thermalservice + meminfo + ps, external smaps samples, failed attempts, package hashes, cleanup and lock proof. Host validation logs are retained locally in `artifacts/plk110-bringup/`.
