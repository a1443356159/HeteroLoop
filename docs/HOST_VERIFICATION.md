# Host verification — 2026-12-11

Current mechanism-wiring sources: **57/57 CTests PASS**, including HAL sensor parsing/NSP-driven URGENT at Android status 0, causal feature feedback and blocked-step retry, autoregressive output feedback, provided tool-result prefill, EOS/capacity, UTF-8 output boundaries and the Python owned-helper/foreign-process guard. The regenerated **661-line** llama.cpp patch applies; **10 translation units + 2 Android-only branch checks** pass. NDK arm64 linking and real PLK110 checks are recorded separately in [MECHANISM_WIRING_REPORT.md](MECHANISM_WIRING_REPORT.md).

The 57 policy fields and existing ablation contracts remain unchanged. Generate-specific CLI options are execution options, not new policy knobs. All synthetic guard fixtures explicitly mark their features valid; default runtime features are unknown.

## Milestone 2 historical verification — 2026-12-10

Workspace: `D:/study/heqiang/端侧/HeteroLoop`, branch `main`, Milestone-2 starting commit `046a435`. Windows host: MinGW-w64 GCC 13.2.0, CMake 3.29.2, Ninja, Python 3.12.10.

## Final observed results

* Clean Release build: **PASS**, all library, replay and test C++ targets compiled with `-Wall -Wextra -Wpedantic -Werror`.
* CTest: **100% tests passed, 0 tests failed out of 53**; final observed CTest run took **7.09 seconds**.
* All prior **41** CTests retained (including the original 31). Milestone 2 adds **12 Android platform groups**, covering 201 assertions.
* Original replay matrix: **54 simulations** (A/B/C × three loads × B0–B5), JSONL validation **PASS**.
* Config validation: **32 JSON presets × A/B/C**, **57 CLI parameters**, Unicode paths, precedence, strict types/ranges/enums, rejected invalid input, profile-only non-execution and 0/400/1000 ms timing windows **PASS**.
* llama.cpp bridge: regenerated **647-line** patch applies cleanly; **10 translation units** compile with all four warning flags, plus **two Android-only syscall branches** checked through explicit Windows POSIX declaration fixtures. Factory/adapter/CLI use actual patched reference-fork headers. The OpenCL extension uses an explicit API/private-type syntax fixture. This is compile-only evidence; NDK ABI/link, full ggml-opencl TU compilation and device execution remain pending.

Commands executed successfully against the final source:

```powershell
cmake --preset host
cmake --build --preset host --parallel 6
ctest --test-dir build/host --output-on-failure --parallel 4
python tools/make_llama_patch.py --reference ../loop-ar-edge/third_party/llama.cpp
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

The bridge verifier uses `git apply --check` on the read-only reference, then applies only to a temporary fixture under this repository's `build/`. It compiles the Ouro loader, ggml graph bridge, device adapter, SM8850 factory/DMA/transfer layer, Android probes, shared CLI parser, Android CLI and OpenCL extension syntax fixture, checks bridge/patch identity, and synchronizes [LLAMA_BRIDGE_VERIFICATION.json](LLAMA_BRIDGE_VERIFICATION.json). No reference source is edited.

## Parameter behavior evidence

The new tests are `ablation_knobs`, `router_policy`, `debt_policy`, `barrier_policy`, `qos_policy`, `admission_policy`, `data_plane_policy`, `timing_policies`, `runtime_policy` and `config_presets`.

They check independent guard thresholds and removal, chunk 1/8/16/32 boundaries, R1/fixed depth, debt cost removal, hysteresis removal, span fragmentation and length, out-of-order closure selection, strict/bounded escalation and read overrides, calibrated GPU reads, numeric ancestry through subsequent HTP graphs, all QoS/memory/thermal thresholds, actual local worker batch-cap rejection and yellow dispatch gap, affinity and utility coefficients, epoch interrupts, transfer decisions, and graph rebuild/hit counts. Runtime future-demand threshold changes admission in a calibrated Final Response fixture.

The numeric-ancestry test executes a three-position mock GPU recovery chain, permits it only under an explicit calibrated read, verifies later HTP computation retains cross-backend ancestry, then restores a native HTP frontier by fixed-token replay. Defaults continue to reject cross-backend Strict reads.

## CLI examples

```powershell
.\build\host\heteroloop_replay.exe --config configs/v1_full.json --trace A --chunk-size 8 --output build/host/full.jsonl
.\build\host\heteroloop_replay.exe --trace B --config configs/ablation_on_demand.json --tool-window-ms 400
.\build\host\heteroloop_replay.exe --trace B --timing-policy demand_aware --tool-window-ms 1000
.\build\host\heteroloop_replay.exe --matrix --config configs/ablation_no_coalesce.json --output build/host/uncoalesced.jsonl
.\build\host\heteroloop_replay.exe --ablation B2 --transport-policy staging_only --graph-cache-enabled 0
python tools/validate_configs.py --replay build/host/heteroloop_replay.exe
```

Effective `policy_config` and `feature_flags` events precede every run. JSON configuration is overridden by CLI independent of argument order. Matrix mode keeps its six B-arm flags frozen while accepting shared mechanism controls. `v1_full.json` enumerates all V1 values; other presets are partial overrides. Existing CLI names and the original B0–B5 table remain compatible.

Example **simulated**, default Idle results from the final matrix:

| Metric | B2 | B5 |
|---|---:|---:|
| Trace A unused repair token-rounds | 64 | 0 |
| Trace B return to first resumed token, ms | 738.12 | 338.12 |
| Trace C immediate-return stall, ms | 738.12 | 738.12 |

These include the configurable 120 ms Strict upgrade wait and first resumed decode, unlike the older 618.12/218.12 ms simulator record that immediately performed catch-up. Tool-result prefill is absent from this small fixture. Graph cache/transport counters are simulated decisions; they are not device allocation/DRAM measurements. `strict_pass` is effective-contract success when read overrides are selected; `native_strict_pass` records native HTP coverage separately.

## Evidence boundary

The [independent audit](DESIGN_ABLATION_AUDIT.md) records source-to-paper traceability and design conflicts. The two design Markdown references, SVG, paper and board were kept unchanged; [their hashes](DESIGN_AUDIT_REFERENCES.json) identify the inspected materials. Writes are confined to HeteroLoop.

**No adb, phone, SSH, 4090 or other hardware execution was performed.** Real GGUF loading/linking/numerical execution, on-device validation of the implemented Android probes, DMA-BUF import/cache synchronization and physical residency accounting, learned held-out gate calibration, full within-token R1 guarding, free-generation quality and Batches A–D / E5.2 / E6 acceptance remain deployment/device work. A host pass does not sign these gates.

## Milestone 2 platform coverage and build boundary

The new groups are `android_proc_mem`, `android_thermal_zones`, `android_htp_inflation`, `android_frame_packets`, `android_frame_qos`, `android_probe_sampler`, `android_weight_audit`, `android_device_contract`, `android_dma_transport`, `android_cli_parity`, `android_cli_dispatch` and `android_device_snapshots`.

Fixtures cover kB conversion and malformed/missing procfs, skin/battery/NSP scaling and Android status, baseline-gated five-sample HTP inflation, valid/stale/future/regressed/malformed/oversize frames, unknown-to-YELLOW and memory/thermal urgency, mailbox handoff, four-point Scheme A fallback, contiguous plane sizing, physical aliases/fenced leases, atomic reservation replacement and failure retention, startup rollback, DMA host errors, asymmetric fallback, failed producer fences, 57-flag parser parity/precedence, six mode dispatch validation, immutable versioned payloads and last-alias memory lifetime.

`cmake --list-presets` accepts both presets. The bash build script has LF line endings and invokes local CMake only. This host has no configured `ANDROID_NDK_ROOT`, `HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT` or target OpenCL paths; no Android cross-link is claimed. The full real factory branch is forced on for bridge syntax verification with `HETEROLOOP_LLAMA=1` and `HETEROLOOP_SM8850_BACKENDS=1`; it cannot accidentally pass by compiling only the host fallback. A CPU-only llama host build retains a factory that explicitly reports unavailable device backends, while Android CMake requires both backend targets.

See [cross-build and Batch A-D execution instructions](ANDROID_SM8850.md), [read-only native/hardware reference identities](ANDROID_PLATFORM_REFERENCES.json) and [bridge verification JSON](LLAMA_BRIDGE_VERIFICATION.json). **Cross-build-ready source / pending device verification** is the release status. The CLI emits diagnostic fixed-history results, not matched-quality free-generation acceptance. Real physical/driver peaks, snapshot-copy control cost, permissions and fault fencing must be measured before device admission. No host pass authorizes Batches A-D.
