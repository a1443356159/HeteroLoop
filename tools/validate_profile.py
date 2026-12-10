import json
import pathlib
import sys

p = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
assert p["schema_version"] == 1
assert (p["model"]["physical_layers"], p["model"]["loop_count"], p["model"]["block_count"]) == (24, 4, 96)
assert len(p["metadata"]["sources"]) == 3
m = p["measurements_ms"]
assert m["htp_round_L512"] == 17.17
assert m["gpu_B4_per_token_L2048"] == 24.57
assert m["feature_increment_L512"] == 3.618
assert m["feature_increment_L2048"] == 11.785
assert all(isinstance(v, (int, float)) and v > 0 for v in m.values())
assert p["proposed_policy"]["mem_floor_MiB"] == 1536
assert "simulation" in p["metadata"]["measurement_scope"]
assert p["historical_quality"]["sample_per_arm"] == 16
print("Profile geometry, source metadata, measurements and policy separation: PASS")
