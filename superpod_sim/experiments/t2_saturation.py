"""T2 CPU-only integration replay and wall-clock diagnostic.

Same four active ranks and eight simultaneous registered copies on both
profiles. Time the full copy submission + event-loop drain, after topology
and route installation. Measure one seeded run twice and compare the raw
canonical JSONL; clocks are never passed to the simulator or its recorder.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

from superpod_sim.fabric.bandwidth import PROFILE_FILES
from superpod_sim.frozen.engine_api import Completed, CopyMode, CopyPlan, EndpointId
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.topology.generator import build_topology

MIB = 1 << 20
PROFILES = ("lab-4", "atlas950-64")
# Four source/target ports are continuously busy; two flows share each port.
PAIRS = (("npu0", "npu1"), ("npu1", "npu2"), ("npu2", "npu3"), ("npu3", "npu0"))


def sample(profile: str, size_mib: int, *, seed: int, keep_events: bool = True,
           pairs: tuple[tuple[str, str], ...] = PAIRS):
    started = perf_counter_ns()
    raw_profile = files("superpod_sim.params").joinpath(PROFILE_FILES[profile]).read_bytes()
    sim = SimKernel(seed=seed, config={"profile": profile, "seed": seed,
                                      "profile_sha256": sha256(raw_profile).hexdigest(),
                                      "size_mib": size_mib, "pairs": pairs, "plane": "ub0",
                                      "copies_per_pair": 2, "warmup_ns": 0,
                                      "calibration": None, "policy_version": None,
                                      "scenario": "t2_saturation_v1"},
                    keep_events=keep_events)
    topology = build_topology(profile)
    plans = []
    for src, dst in pairs:
        route = topology.install_route(sim, src, dst, CopyMode.REGISTERED_ASYNC,
                                       plane="ub0", registered=True)
        plans.extend([CopyPlan(EndpointId(src), EndpointId(dst), size_mib * MIB,
                               1, (), route.token, CopyMode.REGISTERED_ASYNC)] * 2)
    loop_started = perf_counter_ns()
    handles = [sim.CopyAsync(plan) for plan in plans]
    observed = []
    for handle in handles:
        sim.OnComplete(handle, observed.append)
    sim.run()
    finished = perf_counter_ns()
    assert_byte_conservation(sim)
    states = tuple(sim.FenceState(handle) for handle in handles)
    if not all(isinstance(s, Completed) for s in states):
        raise AssertionError(f"undrained registered copy: {states!r}")
    ticks = [s.tick_ns for s in states]
    if sorted(observed) != sorted(ticks):
        raise AssertionError("callback ticks do not match completed fences")
    if len(handles) != len(set(handles)) or len(handles) != 2 * len(pairs):
        raise AssertionError("copy submissions did not get distinct handles")
    # This scenario assumes one outgoing and one incoming pair per active rank.
    expected_bytes = size_mib * MIB * 2
    for src, dst in pairs:
        required = (f"hbm:{src}:read", f"hbm:{dst}:write",
                    f"ub:ub0:{src}:in", f"ub:ub0:{dst}:out")
        for resource in required:
            actual = sim.record.resource_bytes.get(resource, 0)
            if actual != expected_bytes:
                raise AssertionError(
                    f"{profile} {resource}: {actual} != {expected_bytes}")
    sim_ns = max(ticks)
    return {"simulated_ns": sim_ns, "wall_ns": finished - loop_started,
            "wall_with_setup_ns": finished - started, "ticks_ns": ticks}, sim


def build_report(*, repeats: int, sizes_mib: tuple[int, ...],
                 traces: Path | None = None) -> dict:
    rows = []
    for profile in PROFILES:
        for size_mib in sizes_mib:
            samples = []
            reference = None
            for _ in range(repeats):
                result, sim = sample(profile, size_mib, seed=43)
                payload = sim.record.events_bytes()
                if not payload:
                    raise AssertionError("event trace is empty")
                if reference is None:
                    reference = payload
                if payload != reference:
                    raise AssertionError(f"deterministic replay failed: {profile}, {size_mib}")
                samples.append(result)
            assert reference is not None
            if traces:
                sim.record.write(traces / f"{profile}-{size_mib}MiB")
            sim_ns = samples[0]["simulated_ns"]
            wall = median(n["wall_ns"] for n in samples)
            end_to_end = median(n["wall_with_setup_ns"] for n in samples)
            rows.append({"profile": profile, "size_mib": size_mib, "trace_enabled": True,
                         "simulated_ns": sim_ns, "traced_wall_ns_median": wall,
                         "wall_with_setup_ns_median": end_to_end,
                         "sim_over_wall": sim_ns / wall,
                         "sim_over_wall_with_setup": sim_ns / end_to_end,
                         "canonical_sha256": sha256(reference).hexdigest(),
                         "config_sha256": sim.record.config_hash,
                         "trace_byte_identical": True, "samples": samples})
    return {"scenario": "t2_saturation_v1", "seed": 43,
            "platform": platform.platform(), "python": platform.python_version(),
            "active_pairs": PAIRS, "copies_per_pair": 2, "plane": "ub0",
            "runs_per_row": repeats, "rows": rows,
            "gate": {"profile": "lab-4", "size_mib": 1024, "minimum_ratio": 10,
                     "traced": True, "includes_topology_setup": False}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--sizes-mib", type=int, nargs="+", default=(16, 64, 1024))
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--enforce-lab4-gate", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2 or any(size <= 0 for size in args.sizes_mib):
        parser.error("need two or more repeats and positive message sizes")
    if len(set(args.sizes_mib)) != len(args.sizes_mib):
        parser.error("message sizes must be distinct")
    if args.enforce_lab4_gate and 1024 not in args.sizes_mib:
        parser.error("--enforce-lab4-gate requires 1024 MiB")
    report = build_report(repeats=args.repeats, sizes_mib=tuple(args.sizes_mib),
                          traces=args.traces)
    gate_row = next((row for row in report["rows"]
                     if row["profile"] == "lab-4" and row["size_mib"] == 1024), None)
    report["gate"]["passed"] = None if gate_row is None else gate_row["sim_over_wall"] >= 10
    result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
    if args.enforce_lab4_gate and not report["gate"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
