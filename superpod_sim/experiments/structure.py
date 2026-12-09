"""Run structural-only checks for 1024-rank designs; no performance study."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from ..fabric.bandwidth import PROFILE_FILES
from ..topology.asserts import validate
from ..topology.generator import build_topology

PROFILES = ("atlas950-1024-modelarts", "atlas950-1024-product")


def structural_evidence():
    rows = []
    for profile in PROFILES:
        topology = build_topology(profile)
        validate(topology)
        ranks = tuple(e for e in topology.endpoints.values() if e.rank is not None)
        rows.append({
            "profile": profile,
            "status": "structure_only",
            "rank_count": len(ranks),
            "racks": len({(e.pod, e.rack) for e in ranks}),
            "numa_count": sum(e.kind == "numa" for e in topology.endpoints.values()),
            "plane_count": len(topology.membership),
            "external_directional_ports": len(topology.ports),
            "equivalent_external_directional_ports": sum(p.equivalent for p in topology.ports.values()),
            "profile_sha256": sha256(files("superpod_sim.params")
                                     .joinpath(PROFILE_FILES[profile]).read_bytes()).hexdigest(),
            "executed_inference_requests": 0,
            "performance_or_deployment_claim": None,
        })
    return {"basis": "topology structure only; not a 1024-rank performance experiment", "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(structural_evidence(), sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
