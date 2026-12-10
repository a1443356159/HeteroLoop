# Host verification — 2026-12-10

Workspace: `D:/study/heqiang/端侧/HeteroLoop`, branch `main`, audit baseline `26719e6f8e3b99f17b16fc92e042f52ac7c87f34`. Windows host: MinGW-w64 GCC 13.2.0, CMake 3.29.2, Ninja, Python 3.12.10.

## Final observed results

* Clean Release build: **PASS**, all library, replay and test C++ targets compiled with `-Wall -Wextra -Wpedantic -Werror`.
* CTest: **100% tests passed, 0 tests failed out of 41**; final clean-build verification took **5.73 seconds**.
* All original **31** test names/contracts retained. Nine C++ parameter groups and one Python configuration/preset case added.
* Original replay matrix: **54 simulations** (A/B/C × three loads × B0–B5), JSONL validation **PASS**.
* Config validation: **32 JSON presets × A/B/C**, **57 CLI parameters**, Unicode paths, precedence, strict types/ranges/enums, rejected invalid input, profile-only non-execution and 0/400/1000 ms timing windows **PASS**.
* llama.cpp bridge: regenerated **542-line** patch applies cleanly; **3 translation units** compile against actual reference-fork headers with all four warning flags. Cached and transient graph paths compile; no real model execution is implied.

Commands executed successfully against the final source:

```powershell
cmake --preset host
cmake --build --preset host --parallel 6
# Final from-scratch rebuild of all generated C++ objects:
cmake --build --preset host --clean-first --parallel 6
ctest --test-dir build/host --output-on-failure --parallel 4
python tools/make_llama_patch.py --reference ../loop-ar-edge/third_party/llama.cpp
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

The bridge verifier uses `git apply --check` on the read-only reference, then applies only to a temporary fixture under this repository's `build/`. It compiles the Ouro loader, ggml graph bridge and optional device adapter, checks bridge/patch identity, and synchronizes [LLAMA_BRIDGE_VERIFICATION.json](LLAMA_BRIDGE_VERIFICATION.json). No reference source is edited.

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

**No adb, phone, SSH, 4090 or other hardware execution was performed.** Real GGUF loading/linking/numerical execution, Android frame/thermal probes, DMA-BUF import/cache synchronization, physical residency accounting, learned held-out gate calibration, full within-token R1 guarding, free-generation quality and Batches A–D / E5.2 / E6 acceptance remain deployment/device work. A host pass does not sign these gates.
