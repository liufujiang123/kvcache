"""Independently cross-check P5 raw files, paired inputs and four-part timings."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

PHASES = ("graph_and_workload_setup_ns", "simulation_ns",
          "verification_and_metrics_ns", "serialization_ns")


def _json_file(p):
    return json.loads(p.read_bytes())


def _ok(ok, why):
    if not ok:
        raise ValueError(why)


def audit(output):
    root = Path(output).resolve()
    matrix = _json_file(root / "matrix.json")
    timing = _json_file(root / "timing_diagnostic.json")
    pilot = _json_file(root / "pilot.json")
    _ok(matrix["status"] == "complete", "matrix did not reach a complete block boundary")
    selected = matrix["selection"]["selection"]
    cells = matrix["cells"]
    _ok(len(cells) == selected["runs"], "matrix does not have the selected number of cells")
    _ok(len(set(pilot["seeds"])) == 2, "no two-seed pilot")
    clock = {d["relative_dir"]: d for d in timing["runs"]}
    _ok(len(clock) == len(cells) == len(timing["runs"]), "matrix/timing coverage mismatch")
    group = defaultdict(dict)
    totals = {k: 0 for k in PHASES}
    for row in cells:
        rel = row["relative_dir"]
        path = (root / rel).resolve()
        _ok(path.is_relative_to(root) and path != root, f"bad artifact path {rel}")
        spans = clock.pop(rel, None)
        _ok(spans is not None, f"no unique timing for {rel}")
        _ok(all(type(spans.get(k)) is int and spans[k] > 0 for k in PHASES),
            f"missing measured wall-clock phase: {rel}")
        _ok(sum(spans[k] for k in PHASES) == spans["total_ns"], f"timing is not inclusive: {rel}")
        for k in PHASES:
            totals[k] += spans[k]
        cfg = path / "experiment_config.json"
        events = path / "events.jsonl"
        for filename, key in ((cfg, "config_sha256"), (events, "events_sha256")):
            _ok(sha256(filename.read_bytes()).hexdigest() == row[key],
                f"artifact digest mismatch: {filename.name} ({rel})")
        parsed = _json_file(cfg)
        input_spec = {k: v for k, v in parsed.items()
                      if k not in {"treatment", "input_sha256", "capacity_B",
                                   "cache_placement", "prefetch"}}
        encoded = (json.dumps(input_spec, ensure_ascii=False, sort_keys=True,
                              indent=2, allow_nan=False) + "\n").encode("utf-8")
        _ok(sha256(encoded).hexdigest() == row["input_sha256"] == parsed["input_sha256"],
            f"paired-input digest mismatch: {rel}")
        engine = _json_file(path / "config.json")
        _ok(parsed == engine["config"] and engine["seed"] == row["seed"],
            f"P1 and P5 configurations differ: {rel}")
        with events.open(encoding="utf-8") as stream:
            first = json.loads(stream.readline())
        _ok(first["event"] == "config" and first["config"] == parsed
            and first["hash"] == engine["sha256"], f"event configuration mismatch: {rel}")
        evidence = _json_file(path / "evidence.json")
        _ok(all(row[key] == evidence[key] for key in evidence),
            f"evidence manifest mismatch: {rel}")
        metric_path = (root / row["detailed_metrics"]).resolve()
        _ok(metric_path.parent == path and metric_path.name == "experiment_metrics.json",
            f"invalid full-metric file binding: {rel}")
        detail = _json_file(metric_path)
        _ok(all(detail[k] == v for k, v in row["metrics"].items()),
            f"metric payload mismatch: {rel}")
        _ok((path / "metrics.json").is_file(), f"missing raw P1 resource records: {rel}")
        physical = row["metrics"]["activation"]
        _ok(physical["active_hbm_ranks"] == physical["simultaneous_hbm_ranks"] == 64
            and physical["active_ddr_domains"] == 16, f"cell did not exercise 64 modeled ranks: {rel}")
        key = row["scenario"], row["model_proxy"], row["seed"]
        _ok(row["label"] not in group[key], f"duplicate paired case: {rel}")
        group[key][row["label"]] = (row, parsed)
    _ok(not clock, "unexpected timing rows")
    _ok(sum(totals.values()) <= timing["total_ns"], "unaccounted wall-clock total")
    baseline_set = {
        "baseline-static", "baseline-dynamic", "baseline-lru", "baseline-scaleup", "baseline-strong"
    }
    expected = {f"cell-{j:03b}" for j in range(8)} | baseline_set
    profiles = defaultdict(set)
    canonical_workloads = defaultdict(set)
    for (scenario, model, seed), members in group.items():
        _ok(members.keys() == expected, f"missing baseline or factorial level: {scenario}/{model}/{seed}")
        _ok(len({row["input_sha256"] for row, _ in members.values()}) == 1,
            f"seed paired workload mismatch: {scenario}/{model}/{seed}")
        base_cfg = members["cell-000"][1]
        for label, (row, config) in members.items():
            _ok(config["workload"] == base_cfg["workload"], "identifiers alone are not paired workload proof")
            if label != "baseline-scaleup":
                _ok(config["capacity_B"] == base_cfg["capacity_B"], f"capacity changed in paired cell: {label}")
            else:
                _ok(config["capacity_B"] != base_cfg["capacity_B"] and "unpaired" in row["comparison"],
                    "capacity-only baseline must be marked nonpaired")
        profiles[scenario, model].add(seed)
        canonical_workloads[scenario, model].add(json.dumps(base_cfg["workload"], sort_keys=True))
    _ok(all(len(seeds) == selected["paired_seeds"] for seeds in profiles.values()),
        "seed count does not match plan")
    _ok(all(len(values) == selected["paired_seeds"] for values in canonical_workloads.values()),
        "changing seed did not change the workload")
    return dict(checked_cells=len(cells), checked_paired_blocks=len(group), checked_raw_event_digests=len(cells),
                modeled_active_ranks_per_cell=64, phases_inclusive_ns=totals,
                matrix_wall_ns=timing["total_ns"], pilot_wall_ns=pilot["total_ns"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.output), sort_keys=True))


if __name__ == "__main__":
    main()
