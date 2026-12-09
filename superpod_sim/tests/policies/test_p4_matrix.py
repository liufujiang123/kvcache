import json
import os
from itertools import product
from pathlib import Path
import subprocess
import sys


def test_atlas64_eight_way_comparison_uses_same_fixed_inputs_and_backend(tmp_path):
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-m", "superpod_sim.policies.replay", "--output", str(tmp_path)],
        cwd=root, env={**os.environ, "PYTHONHASHSEED": "155"},
        capture_output=True, text=True, timeout=60,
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
    assert shared[0]["common_backend"] == "registered_async"
    for (elastic, aware, joint), cell in cells.items():
        assert cell["allocation"]["failed"] == (0 if elastic else 2)
        assert cell["placements"] and set(cell["placements"]) == {int(aware)}
        hits = cell["hits"]
        assert hits["checkpoint_hit_tokens"]["reused_tokens"] > 0 if joint else (
            hits["checkpoint_hit_tokens"]["reused_tokens"] == 0)
        assert hits["sparse_index_hit_tokens"]["reused_tokens"] is None
        assert cell["basis"] == "simulation_only_not_hardware_calibrated"
        events = (tmp_path / f"cell-{int(elastic)}{int(aware)}{int(joint)}" / "events.jsonl").read_text()
        attribution = "topology_policy" if aware else "fixed_backend_default"
        assert any(e.get("attribution") == attribution for e in map(json.loads, events.splitlines()))
