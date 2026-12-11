"""Reproducible Tier-1 host hyperparameter sweep over heteroloop_replay."""
import argparse
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_replay(exe, extra_args):
    cmd = [str(exe), *map(str, extra_args)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    summary = next(e for e in reversed(events) if e["event"] == "summary")
    cfg = next(e for e in events if e["event"] == "policy_config")
    return {"args": [str(a) for a in extra_args], "summary": summary, "effective_subset": {
        k: cfg[k] for k in (
            "adaptive_depth", "fixed_output_depth", "chunk_size", "debt_aware_router",
            "token_safety_guard", "hysteresis_calm_window", "allow_r1_exit", "risk_lambda",
            "span_coalescing", "max_span_len", "monotonic_closure", "timing_policy",
            "periodic_lag", "barrier_mode_override", "strict_escalation_ms", "max_gpu_batch",
            "allow_b8", "affinity_mode", "yellow_batch_gap_ms", "transport_policy", "graph_cache_enabled"
        )
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=pathlib.Path, default=ROOT / "build/host/heteroloop_replay.exe")
    parser.add_argument("--output", type=pathlib.Path, default=ROOT / "docs/HP_PRELIM_HOST_RESULTS.json")
    args = parser.parse_args()
    exe = args.replay.resolve()

    results = {
        "schema_version": 1,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "executable": str(exe),
        "simulation": True,
        "axes": {}
    }

    # Axis 1: Decision Granularity (with adaptive_depth enabled across Traces A & B)
    axis1 = []
    for trace in ("A", "B"):
        for chunk in (1, 8, 16, 32, 2048):
            row = run_replay(exe, ["--trace", trace, "--adaptive-depth", "1", "--chunk-size", str(chunk)])
            row["trace"] = trace
            row["chunk_size"] = chunk
            axis1.append(row)
    results["axes"]["axis1_decision_granularity"] = axis1

    # Axis 2: Method 1 Router & Guard controls (Trace A & B with adaptive_depth=1)
    axis2 = []
    m1_cases = [
        ("baseline_adaptive", ["--adaptive-depth", "1"]),
        ("no_debt_router", ["--adaptive-depth", "1", "--debt-aware-router", "0"]),
        ("risk_lambda_5", ["--adaptive-depth", "1", "--risk-lambda", "5"]),
        ("risk_lambda_20", ["--adaptive-depth", "1", "--risk-lambda", "20"]),
        ("no_safety_guard", ["--adaptive-depth", "1", "--token-safety-guard", "0"]),
        ("calm_0", ["--adaptive-depth", "1", "--hysteresis-calm-window", "0"]),
        ("calm_4", ["--adaptive-depth", "1", "--hysteresis-calm-window", "4"]),
        ("calm_16", ["--adaptive-depth", "1", "--hysteresis-calm-window", "16"]),
        ("allow_r1_exit", ["--adaptive-depth", "1", "--allow-r1-exit", "1"]),
    ]
    for trace in ("A", "B"):
        for name, flags in m1_cases:
            row = run_replay(exe, ["--trace", trace, *flags])
            row["case"] = name
            row["trace"] = trace
            axis2.append(row)
    results["axes"]["axis2_router_and_guard"] = axis2

    # Axis 3: Method 2 Debt & Closure
    axis3 = []
    for trace in ("A", "B", "C"):
        for name, flags in [
            ("coalesce_16_mono", ["--span-coalescing", "1", "--max-span-len", "16", "--monotonic-closure", "1"]),
            ("coalesce_8_mono", ["--span-coalescing", "1", "--max-span-len", "8", "--monotonic-closure", "1"]),
            ("coalesce_4_mono", ["--span-coalescing", "1", "--max-span-len", "4", "--monotonic-closure", "1"]),
            ("no_coalesce", ["--span-coalescing", "0"]),
            ("no_monotonic_closure", ["--monotonic-closure", "0"]),
        ]:
            row = run_replay(exe, ["--trace", trace, *flags])
            row["case"] = name
            row["trace"] = trace
            axis3.append(row)
    results["axes"]["axis3_debt_and_closure"] = axis3

    # Axis 4: Timing Policy x Tool-Wait x Traces A/B/C + periodic lag
    axis4 = []
    for trace in ("A", "B", "C"):
        windows = (0, 400, 1000) if trace == "B" else (0,)
        for policy in ("immediate", "on_demand", "periodic", "demand_aware"):
            for win in windows:
                row = run_replay(exe, ["--trace", trace, "--timing-policy", policy, "--tool-window-ms", str(win)])
                row["trace"] = trace
                row["timing_policy"] = policy
                row["tool_window_ms"] = win
                axis4.append(row)
    for lag in (2, 4, 8):
        row = run_replay(exe, ["--trace", "B", "--timing-policy", "periodic", "--periodic-lag", str(lag), "--tool-window-ms", "400"])
        row["trace"] = "B"
        row["timing_policy"] = f"periodic_lag_{lag}"
        row["periodic_lag"] = lag
        axis4.append(row)
    results["axes"]["axis4_timing_policies"] = axis4

    # Axis 5: Causal Barrier & Escalation
    axis5 = []
    for mode in ("auto", "strict", "bounded", "best_available", "fixed_lag"):
        row = run_replay(exe, ["--trace", "B", "--barrier-mode-override", mode, "--tool-window-ms", "400"])
        row["barrier_mode_override"] = mode
        axis5.append(row)
    for esc in (60, 120, 240):
        row = run_replay(exe, ["--trace", "C", "--timing-policy", "on_demand", "--strict-escalation-ms", str(esc)])
        row["strict_escalation_ms"] = esc
        axis5.append(row)
    results["axes"]["axis5_barrier_and_escalation"] = axis5

    # Axis 6: Batch, Affinity, Yellow Gap & B0..B5 x Loads
    axis6_knobs = []
    for bcap, b8 in ((1, 0), (2, 0), (4, 0), (8, 1)):
        row = run_replay(exe, ["--trace", "B", "--timing-policy", "immediate", "--max-gpu-batch", str(bcap), "--allow-b8", str(b8)])
        row["case"] = f"batch_{bcap}_b8_{b8}"
        axis6_knobs.append(row)
    for aff in ("bidirectional", "gpu_only", "htp_only"):
        row = run_replay(exe, ["--trace", "B", "--timing-policy", "immediate", "--affinity-mode", aff])
        row["case"] = f"affinity_{aff}"
        axis6_knobs.append(row)
    for gap in (0, 5, 10, 20):
        row = run_replay(exe, ["--trace", "B", "--timing-policy", "immediate", "--load", "Steady-FG", "--yellow-batch-gap-ms", str(gap)])
        row["case"] = f"yellow_gap_{gap}"
        axis6_knobs.append(row)
    results["axes"]["axis6_batch_affinity_qos_knobs"] = axis6_knobs

    matrix = []
    for trace in ("A", "B", "C"):
        for load in ("Idle", "Steady-FG", "Burst-FG"):
            for arm in range(6):
                row = run_replay(exe, ["--trace", trace, "--load", load, "--ablation", f"B{arm}"])
                row["trace"] = trace
                row["load"] = load
                row["ablation"] = f"B{arm}"
                matrix.append(row)
    results["axes"]["axis6_b0_to_b5_matrix"] = matrix

    # Axis 7: Data Plane & Graph Cache
    axis7 = []
    for tp in ("asymmetric", "staging_only", "dmabuf_only"):
        row = run_replay(exe, ["--trace", "B", "--timing-policy", "immediate", "--transport-policy", tp])
        row["case"] = f"transport_{tp}"
        axis7.append(row)
    for gc in (1, 0):
        row = run_replay(exe, ["--trace", "B", "--graph-cache-enabled", str(gc)])
        row["case"] = f"graph_cache_{gc}"
        axis7.append(row)
    results["axes"]["axis7_data_plane_and_cache"] = axis7

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    total = sum(len(v) for v in results["axes"].values())
    print(f"Completed host hyperparameter preliminary sweep: {total} runs -> {args.output}")


if __name__ == "__main__":
    main()
