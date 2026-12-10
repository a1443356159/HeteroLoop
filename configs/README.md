# Ablation presets

Run from the repository root with `build/host/heteroloop_replay.exe --config configs/<name>.json`.
Every JSON file is tested on A/B/C by `tools/validate_configs.py`. Files are partial overrides except `v1_full.json`, which enumerates the 57 V1 defaults.

| Preset(s) | Controlled experiment |
|---|---|
| `v1_full` | Adaptive runtime policy defaults; B5 demand/resource flags |
| `b0` … `b5` | Exact original six-flag B-arm configurations with frozen output schedule |
| `fixed_r1` … `fixed_r4` | Fixed output depth; other B-arm policies retained |
| `ablation_immediate`, `ablation_on_demand`, `ablation_periodic_lag4` | Timing controls; default timing is demand-aware |
| `ablation_fixed_lag4` | Periodic timing plus calibrated bounded Lag=4 read diagnostic |
| `ablation_token_level`, `ablation_chunk8`, `ablation_chunk32`, `ablation_task_level` | Decision granularity: Token (`1`) vs Chunk (`8/16/32`, default `16`) vs Task/Stage-level (`2048`) |
| `ablation_no_coalesce`, `ablation_no_closure` | Fragmented one-token jobs / removal of monotonic scheduling filter |
| `ablation_no_guard`, `ablation_no_debt_router`, `ablation_no_stage_prior`, `ablation_no_hysteresis`, `ablation_r1` | Independent Method 1 controls; adaptive routing explicitly enabled |
| `ablation_gpu_only_affinity`, `ablation_htp_only_affinity` | Optional repair placement; mandatory native HTP safety remains |
| `ablation_b1`, `ablation_b8_idle` | GPU batch cap; B8 additionally needs idle GREEN and profile evidence |
| `ablation_staging_only`, `ablation_dmabuf_only`, `ablation_no_graph_cache` | Transfer selection and ggml graph reuse |

Use `--tool-window-ms 0/400/1000` for Tool-Wait comparisons. Override any JSON value using the equivalent CLI flag, for example `--strict-escalation-ms 60`, `--max-span-len 8`, `--hysteresis-calm-window 0`, `--allow-calibrated-gpu-strict true`, or `--transport-policy asymmetric`.

`--matrix` allows shared mechanism overrides but rejects any override of the six frozen B-arm flags. Consequently use `--matrix --config configs/ablation_no_coalesce.json` for a shared fragmentation control and individual `--ablation B0` … `B5` runs for the original arms. Adaptive presets and the complete V1 manifest are for individual runs.

Presets prepare controlled host/deployment policies. The host fixture supplies synthetic risk/resource inputs and mock transport/cache counters; threshold sensitivity is tested with independent provoking inputs in the C++ suite. See [the audit](../docs/DESIGN_ABLATION_AUDIT.md) for exact semantics, paper/design differences and outstanding device work.
