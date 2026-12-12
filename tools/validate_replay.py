import json
import pathlib
import sys

events = [json.loads(s) for s in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
assert all(e["event_seq"] == i + 1 for i, e in enumerate(events))
summaries = {(e["trace"], e["load"], e["ablation"]): e for e in events if e["event"] == "summary"}
assert len(summaries) == 54
# B5 has no optional dispatch during the burst. It still has to observe RED,
# wait through hysteresis and only then dispatch Tool-Wait recovery.
burst = [e for e in events if e["trace"] == "B" and e["load"] == "Burst-FG" and e["ablation"] == 5]
start = next(e["monotonic_ms"] for e in burst if e["event"] == "tool_start")
end = next(e["monotonic_ms"] for e in burst if e["event"] == "tool_return")
assert any(e["event"] == "qos_sample" and e["tier"] == 2 and e["monotonic_ms"] <= start for e in burst)
first = next(e["monotonic_ms"] for e in burst if e["event"] == "job_dispatch" and e["monotonic_ms"] >= start)
assert start < first < end
for load in ("Idle", "Steady-FG", "Burst-FG"):
    for trace in ("A", "B", "C"):
        for b in range(6):
            e = summaries[trace, load, b]
            assert e["simulation"] and e["strict_pass"]
            assert e["tokens"] > 0 and e["final_commit_seq"] > 0
            assert 0 <= e["waste_token_rounds"] <= e["repair_token_rounds"]
    assert summaries["A", load, 5]["waste_token_rounds"] < summaries["A", load, 2]["waste_token_rounds"]
    assert summaries["B", load, 5]["tool_resume_stall_ms"] < summaries["B", load, 2]["tool_resume_stall_ms"]
    assert summaries["C", load, 5]["tool_resume_stall_ms"] > summaries["B", load, 5]["tool_resume_stall_ms"]
print("54 simulations: strict reads, counters, Trace A waste and Trace B/C resume timing: PASS")
