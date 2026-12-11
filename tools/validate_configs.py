"""Strict schema, CLI precedence, all preset traces, and per-parameter CLI round trips.

No hardware, network, or files outside this repository are used.
"""
import argparse
import json
import math
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--replay", type=pathlib.Path, required=True)
args = parser.parse_args()
EXE = str(args.replay.resolve())


def run(*options, ok=True):
    options = (("--experiment", "custom") + options) if "--matrix" not in options and "--ablation" not in options else options
    result = subprocess.run([EXE, *map(str, options)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert (result.returncode == 0) == ok, (options, result.stdout[-1000:], result.stderr)
    if not ok:
        return []
    return [json.loads(line) for line in result.stdout.splitlines()]


def config(events):
    return next(e for e in events if e["event"] == "policy_config")


baseline = config(run("--profile-only", "1"))
assert run("--profile-only", "1")[-1]["tokens"] == 0
metadata = {"event", "schema_version", "event_seq", "monotonic_ms", "trace", "load", "ablation"}
defaults = {k: v for k, v in baseline.items() if k not in metadata}
assert len(defaults) >= 50
presets = sorted((ROOT / "configs").glob("*.json"))
assert len(presets) >= 8
for path in presets:
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict) and raw and set(raw) <= set(defaults), path
    for trace in "ABC":
        events = run("--config", path, "--trace", trace)
        actual = config(events)
        assert all(actual[key] == value for key, value in raw.items()), path
        summary = events[-1]
        assert summary["event"] == "summary" and summary["strict_pass"] and summary["simulation"], path
        assert 0 <= summary["waste_token_rounds"] <= summary["repair_token_rounds"], path
        assert all(math.isfinite(v) for v in summary.values() if isinstance(v, float))
        assert all(event["event_seq"] == i + 1 for i, event in enumerate(events))

# Every field in the schema has a real command-line spelling and typed validation.
# Consumer behavior is separately exercised by the nine C++ parameter test groups.
for key, value in defaults.items():
    flag = "--" + key.replace("_", "-")
    cli = str(int(value)) if isinstance(value, bool) else str(value)
    events = run("--profile-only", "1", flag, cli)
    assert config(events)[key] == value, key
    if isinstance(value, bool):
        run(flag, "maybe", ok=False)
    elif isinstance(value, (int, float)):
        run(flag, "-1", ok=False)
    else:
        run(flag, "invalid_enum", ok=False)

with tempfile.TemporaryDirectory(prefix="config-check-", dir=ROOT / "build") as tmp:
    path = pathlib.Path(tmp) / "配置.json"
    path.write_text('{"chunk_size":32,"timing_policy":"immediate","graph_cache_enabled":false}', encoding="utf-8")
    actual = config(run("--chunk-size", "8", "--config", path, "--profile-only", "true"))
    assert actual["chunk_size"] == 8 and actual["timing_policy"] == "immediate" and not actual["graph_cache_enabled"]
    for bad in ({"chunk_size": 1.25}, {"adaptive_depth": 1}, {"max_gpu_batch": 3}, {"typo": True}, {"mem_floor_mib": 3000}, {"epoch_ms": 0}):
        path.write_text(json.dumps(bad), encoding="utf-8")
        run("--config", path, ok=False)
    path.write_text('{"chunk_size":8,"chunk_size":16}', encoding="utf-8")
    run("--config", path, ok=False)

run("--matrix", "--adaptive-depth", "1", ok=False)
run("--chunk-size", ok=False)
run("--chunk-size", "NaN", ok=False)
run("--chunk-size", "1 trailing", ok=False)
run("--tool-window-ms", "-1", ok=False)
for timing in ("immediate", "on_demand", "periodic", "demand_aware"):
    for window in (0, 400, 1000):
        e = run("--trace", "B", "--timing-policy", timing, "--tool-window-ms", window)
        assert e[-1]["strict_pass"]
        assert next(x for x in e if x["event"] == "tool_start")["actual_window_ms"] == window
print(f"{len(presets)} presets x A/B/C; {len(defaults)} CLI parameters; types, precedence, negative cases, timing windows: PASS")
