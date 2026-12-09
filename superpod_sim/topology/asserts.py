"""Check physical counts, one-way cuts and bindings before simulation starts."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .generator import Topology


class TopologyError(ValueError):
    pass


def require(valid: bool, message: str) -> None:
    if not valid:
        raise TopologyError(message)


def validate(topology: Topology) -> None:
    p = topology.profile
    endpoints = topology.endpoints
    ranks = [e for e in endpoints.values() if e.kind != "numa"]
    numas = [e for e in endpoints.values() if e.kind == "numa"]
    require(len(ranks) == p.val("npu_count"), "accelerator count")
    require(len(numas) == p.val("cpu_numa_domain_count"), "NUMA domain count")
    require({e.rank for e in ranks} == set(range(len(ranks))), "rank IDs must be unique and complete")
    for d in ranks:
        h = endpoints.get(d.numa or "")
        require(bool(h and h.kind == "numa" and (d.pod, d.rack, d.node) == (h.pod, h.rack, h.node)),
                f"rank {d.rank}: binding must point to a NUMA domain on the same host")
    expected = p.val("accelerators_per_node", len(ranks))
    require(set(Counter(d.node for d in ranks).values()) == {expected}, "devices per host")
    require(0 < len(topology.membership) == p.val("ub_plane_count"), "plane count")
    require(all(topology.membership.values()), "empty modeled plane")
    require(set().union(*topology.membership.values()) == {e.name for e in ranks}, "invalid plane membership")
    seen = set()
    for plane, members in topology.membership.items():
        for ep in members:
            up, dn = topology.internal_port_pair(ep, plane)
            require(up.name not in seen and dn.name not in seen and up.name != dn.name and
                    up.reverse == dn.name and dn.reverse == up.name and up.source == dn.destination
                    and up.destination == dn.source, "invalid local duplex pair")
            seen.update((up.name, dn.name))
    require(len(seen) == 2 * sum(map(len, topology.membership.values())), "local directional port count")
    for name, p_edge in topology.ports.items():
        rev = topology.ports.get(p_edge.reverse)
        require(bool(rev and rev.reverse == name and rev.name != name and rev.source == p_edge.destination
                     and rev.destination == p_edge.source and rev.plane == p_edge.plane
                     and rev.spec_Bps == p_edge.spec_Bps and rev.source_rack == p_edge.destination_rack
                     and rev.destination_rack == p_edge.source_rack),
                f"{name}: incorrect reverse port")
    out = [edge for edge in topology.ports.values() if edge.source_rack is not None]
    if p.name == "atlas950-1024-modelarts":
        require(len(out) == 2048 and len(topology.ports) == 4096, "ModelArts uplink port count")
        require(set(Counter((e.source_rack, e.plane) for e in out).values()) == {16}, "16 per cabinet/plane")
        require(set(Counter(e.source for e in out).values()) == {32}, "32 per L1 blade")
        require(set(Counter(e.destination for e in out).values()) == {128}, "128 per L2 spine")
        require(len({(e.source, e.source_socket) for e in out}) == len(out), "duplicated L1 socket")
        require(len({(e.destination, e.destination_socket) for e in out}) == len(out), "duplicated L2 socket")
        require(p.val("interconnect_cabinet_count") == 2, "incorrect ModelArts edition")
        for cabinet in range(16):
            for plane in topology.membership:
                for direction in ("in", "out"):
                    cap = topology.cut_rate(cabinet, plane, direction=direction, spec=True)
                    require(cap == 1_600_000_000_000 and
                            0 < topology.cut_rate(cabinet, plane, direction=direction) <= cap,
                            "effective cut exceeds documented directional upper bound")
    elif p.name in ("atlas950-1024-product", "multi-superpod"):
        count = 16 if p.name == "atlas950-1024-product" else 2
        require(len(out) == count and len(topology.ports) == 2 * count, "equivalent directional cut count")
        require(all(e.equivalent and e.spec_Bps is None for e in out), "undocumented wiring must remain equivalent")
        if p.name == "atlas950-1024-product":
            require(p.val("interconnect_cabinet_count") == 4, "incorrect product edition")
    else:
        require(not topology.ports, "single cabinet has no external links")
