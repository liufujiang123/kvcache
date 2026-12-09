import json
import os
from itertools import product
from pathlib import Path
import subprocess
import sys

from superpod_sim.policies.replay import Flags, run_cell


def test_atlas64_eight_way_comparison_uses_same_fixed_inputs_and_backend(tmp_path):
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-m", "superpod_sim.policies.replay", "--output", str(tmp_path)],
        cwd=root, env={**os.environ, "PYTHONHASHSEED": "155"},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    matrix = json.loads((tmp_path / "matrix.json").read_text())
    assert set(matrix["baselines"]) == {"static", "dynamic", "lru", "scaleup"}
    cells = {
        (c["config"]["flags"]["elastic"], c["config"]["flags"]["topology"],
         c["config"]["flags"]["joint"]): c for c in matrix["factorial"]
    }
    assert cells.keys() == set(product((False, True), repeat=3))
    shared = [{k: v for k, v in row["config"].items() if k != "flags"} for row in cells.values()]
    assert all(cfg == shared[0] for cfg in shared)
    assert shared[0]["profile"] == "atlas950-64" and shared[0]["prefetch"] is False
    assert shared[0]["common_backend"] == "registered_async" and shared[0]["active_devices"] == 64
    assert {b["activation"]["concurrent_hbm_ranks"] for b in matrix["baselines"].values()} == {64}

    ranks = {f"npu{i}" for i in range(64)}
    for (elastic, aware, joint), cell in cells.items():
        assert cell["allocation"]["attempts"] == 64
        assert cell["allocation"]["failed"] == (0 if elastic else 32)
        assert cell["placements"] and set(cell["placements"]) == {int(aware)}
        activation = cell["activation"]
        assert set(activation["active_npu_ranks"]) == ranks
        assert len(activation["active_numa_domains"]) == activation["request_groups"] == 16
        assert activation["concurrent_hbm_ranks"] == 64
        assert cell["cpu_ns_by_kind"]["p4_host_prepare"] > 0
        resources = {r["resource"]: r for r in cell["resources"] if r["bytes"]}
        assert all(f"hbm:{rank}:shared" in resources for rank in ranks)
        assert all(f"ddr:numa{i}:shared" in resources for i in range(16))
        hits = cell["hits"]
        if joint:
            assert hits["checkpoint_hit_tokens"]["reused_tokens"] > 0
        else:
            assert hits["checkpoint_hit_tokens"]["reused_tokens"] == 0
        assert hits["sparse_index_hit_tokens"]["reused_tokens"] is None
        assert cell["basis"] == "simulation_only_not_hardware_calibrated"
        events = (tmp_path / f"cell-{int(elastic)}{int(aware)}{int(joint)}" / "events.jsonl").read_text()
        timeline = list(map(json.loads, events.splitlines()))
        by_kind = {}
        for e in timeline:
            by_kind.setdefault(e["event"], []).append(e)
        attribution = "topology_policy" if aware else "fixed_backend_default"
        assert {e["attribution"] for e in by_kind["p4_placement"]} == {attribution}

        manifests = by_kind["p4_group_manifest"]
        assert len(manifests) == 16 and {r for e in manifests for r in e["ranks"]} == ranks
        assert all(e["next_background_dst"] not in e["ranks"] for e in manifests)
        assert all(e["previous_background_src"] not in e["ranks"] for e in manifests)
        by_tick = {}
        for e in by_kind["request_arrival"]:
            by_tick.setdefault(e["tick_ns"], set()).add(e["request"].split(":")[0])
        assert len(by_tick) == 4 and {len(g) for g in by_tick.values()} == {16}
        assert len(by_kind["p4_first_decode_gate"]) == 64 - cell["allocation"]["failed"]

        # A successful plan must run P1 copies, obtain the actual completion
        # fences, publish them, and pass the same handles into the Decode gate.
        fences = {e["copy"]: e["tick_ns"] for e in by_kind["fence"]}
        published = {e["copy"]: e["tick_ns"] for e in by_kind["publish"]}
        links = {}
        for e in by_kind["p4_request_copy"]:
            links.setdefault(e["request"], set()).add(e["copy"])
        for e in by_kind["p4_first_decode_gate"]:
            assert set(e["copies"]) == links[e["request"]]
            assert all(fences[h] <= published[h] <= e["tick_ns"] for h in e["copies"])

    timing = json.loads((tmp_path / "timing_diagnostic.json").read_text())
    assert timing["active_devices"] == 64 and len(timing["runs"]) == 16
    assert timing["total_ns"] >= sum(d["total_ns"] for d in timing["runs"].values())
    for run in timing["runs"].values():
        assert run["graph_and_workload_setup_ns"] > 0 and run["simulation_ns"] > 0
        assert run["total_ns"] == sum(v for k, v in run.items() if k != "total_ns")
    assert "timing" not in matrix


def test_four_rank_diagnostic_is_separate_and_does_not_change_canonical_metrics():
    timing = {}
    flags = Flags(elastic=True, topology=True, joint=True)
    with_timing = run_cell(flags, active_devices=4, timing=timing)
    assert with_timing == run_cell(flags, active_devices=4)
    assert with_timing["activation"]["concurrent_hbm_ranks"] == 4
    assert with_timing["activation"]["request_groups"] == 1
    assert with_timing["allocation"]["attempts"] == 4
    assert timing["graph_and_workload_setup_ns"] > 0


def test_64_rank_events_and_metrics_are_reproducible_across_hash_seeds(tmp_path):
    script = """
from sys import argv
from superpod_sim.policies.replay import run_cell, Flags
run_cell(Flags(True, True, True), factorial=True, output=argv[1])
"""
    root = Path(__file__).resolve().parents[3]
    for seed in (1, 947):
        proc = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path / str(seed))], cwd=root,
            env={**os.environ, "PYTHONHASHSEED": str(seed)}, capture_output=True, text=True, timeout=45,
        )
        assert not proc.returncode, proc.stdout + proc.stderr
    for name in ("events.jsonl", "p4_metrics.json"):
        assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "947" / name).read_bytes()
