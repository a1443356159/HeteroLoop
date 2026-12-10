# Host verification — 2026-12-10

Workspace: `D:/study/heqiang/端侧/HeteroLoop`, branch `main`. Verification used Windows, MinGW-w64 GCC 13.2.0, CMake 3.29.2, Ninja, and Python 3.12. No Android device, remote server, or GPU experiment was used. The two staged design Markdown files and architecture SVG were kept unchanged.

Commands executed successfully against the final source:

```powershell
cmake --preset host
cmake --build --preset host --parallel 6
ctest --test-dir build/host --output-on-failure --parallel 4
python tools/verify_llama_bridge.py --reference ../loop-ar-edge/third_party/llama.cpp
```

Observed final CTest result: **100% tests passed, 0 tests failed out of 31**, total test time 1.76 seconds. This includes 28 C++ contract cases (including `length_batch`, `router_r1`, and end-to-end 3-Method `design_e2e`), the 54-simulation matrix, profile validation, and JSONL replay validation. The core library compiled with `-Wall -Wextra -Wpedantic -Werror`. The patch is 539 lines (`llama_hl_run` static graph caching + cache invalidation hooks included) and applies cleanly to the inspected reference. Three translation units passed compile-only checks against actual fork headers: the Ouro model loader, ggml graph bridge, and optional device backend. The script changed only an isolated fixture under this repository's ignored `build/` directory. Reference file identities are preserved in [the bridge record](LLAMA_BRIDGE_VERIFICATION.json).

Additional CLI checks:

```powershell
.\build\host\heteroloop_replay.exe --trace A --ablation B5 --adaptive-depth 1 --output build/host/adaptive.jsonl
.\build\host\heteroloop_replay.exe --trace B --ablation B5 --profile-only 1 --output build/host/profile-only.jsonl
```

The adaptive run served both depths 2 and 4. The observational run emitted no token execution. The 54-run matrix output is `build/host/matrix.jsonl`; generated artifacts are ignored by Git. Example **simulated** Idle comparisons from the final matrix:

| Mechanism | B2 | B5 |
|---|---:|---:|
| Trace A unused repair, token-rounds | 64 | 0 |
| Trace B tool return to first resumed token, ms | 618.12 | 218.12 |
| Trace C immediate-return stall, ms | 618.12 | 618.12 |

These results validate the host scheduler mechanism and accounting. They do not establish device performance, numerical equivalence of a real model, held-out output quality, frame-tail SLOs, memory peaks, or power. Android cross-compilation, full llama.cpp/model linking and execution, DMA-BUF driver integration, native HTP equivalence and Batches A–D remain device/deployment acceptance work. The default host build is self-contained and does not require the engineering-reference directories.

Remote preflight failed with `Could not resolve host: github.com`. Local Git commits are independent of this network restriction; retry publication with `git push -u origin main` when connectivity is available.
