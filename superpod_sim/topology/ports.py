"""Directed fabric ports; logical port coordinates preserve documented wiring."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    source: str
    destination: str
    reverse: str
    network: str
    plane: str
    source_rack: int | None
    destination_rack: int | None
    spec_Bps: int | None
    equivalent: bool
    source_socket: str | None = None
    destination_socket: str | None = None


def duplex(
    name: str, source: str, dest: str, network: str, plane: str,
    source_rack: int | None, destination_rack: int | None, *,
    spec_Bps: int | None = None, equivalent: bool = True,
    source_socket: str | None = None, destination_socket: str | None = None,
) -> tuple[Port, Port]:
    return (
        Port(name + ":up", source, dest, name + ":down", network, plane,
             source_rack, destination_rack, spec_Bps, equivalent, source_socket, destination_socket),
        Port(name + ":down", dest, source, name + ":up", network, plane,
             destination_rack, source_rack, spec_Bps, equivalent, destination_socket, source_socket),
    )


def modelarts_link(rack: int, plane: int, pic: int, spine: int, lane: int) -> str:
    return f"ub-uplink:rack{rack}:plane{plane}:pic{pic}:spine{spine}:lane{lane}"


def modelarts_ports() -> tuple[Port, ...]:
    """Table 2 of ModelArts A5 1024-card topology, not the product edition.

    Each L1 blade carries two planes. Within a plane, every PIC's first pair
    goes to spine 0 and second pair to spine 1. There are eight rows of
    sixteen cabinet positions in each spine. A row and cabinet ID are
    logical port coordinates, not a claim about firmware port numbering.
    """
    edges = []
    for rack, plane, pic, spine, lane in product(range(16), range(8), range(4), range(2), range(2)):
        edges.extend(duplex(
            modelarts_link(rack, plane, pic, spine, lane),
            f"rack{rack}.l1.blade{plane // 2}", f"l2.plane{plane}.spine{spine}",
            "ub-uplink", f"ub{plane}", rack, None, spec_Bps=100_000_000_000, equivalent=False,
            source_socket=f"plane{plane % 2}.pic{pic + 1}.port{2 * spine + lane + 1}",
            destination_socket=f"row{2 * pic + lane + 1}.rack{rack}",
        ))
    return tuple(edges)


def equivalent_ports(name: str, racks: int, pods: int) -> tuple[Port, ...]:
    if name == "atlas950-1024-product":
        return tuple(p for rack in range(racks) for p in duplex(
            f"ub-cut:rack{rack}", f"rack{rack}.aggregate", "ub.equivalent-spine",
            "ub-cut", "ub0", rack, None,
        ))
    if name == "multi-superpod":
        return tuple(p for pod in range(pods) for p in duplex(
            f"roce-cut:pod{pod}", f"pod{pod}.rnic-equivalent", "roce.equivalent-spine",
            "roce-cut", "roce0", pod, None,
        ))
    return ()
