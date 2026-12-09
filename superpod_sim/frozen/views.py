"""Immutable policy observations for the v0.9 draft, pending T1 sign-off.

An engine must construct the exact view class authorized for each policy.
Passing a richer subclass as a poorer tier would leak information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar


@dataclass(frozen=True, slots=True)
class Window:
    """Half-open observation interval [start_ns, end_ns), ending at/before now."""

    start_ns: int
    end_ns: int


T = TypeVar("T", covariant=True)


@dataclass(frozen=True, slots=True)
class Observed(Generic[T]):
    """Window and generation of a point sample or historical summary."""

    window: Window
    generation: int
    value: T


@dataclass(frozen=True, slots=True)
class StateOccupancy:
    state_kind: str
    occupied_bytes: int


@dataclass(frozen=True, slots=True)
class RefcountBin:
    refcount: int
    object_count: int


@dataclass(frozen=True, slots=True)
class CheckpointBin:
    token_offset: int
    checkpoint_count: int


@dataclass(frozen=True, slots=True)
class ReuseDistanceBin:
    """Inclusive lower, exclusive upper distance in completed requests."""

    lower_requests: int
    upper_requests: int | None  # None is the open-ended final bin.
    sample_count: int


@dataclass(frozen=True, slots=True)
class LinkBandwidth:
    """Conservative observed payload bandwidth in a directed link."""

    link_id: str
    bytes_per_second: float


@dataclass(frozen=True, slots=True)
class TrafficBucket:
    plane_id: str
    direction: str
    inflight_bytes: int


@dataclass(frozen=True, slots=True)
class HBMContention:
    """Fractions of demanded read/write service time spent sharing bandwidth."""

    device_id: str
    read_fraction: float
    write_fraction: float


@dataclass(frozen=True, slots=True)
class NUMAOwnership:
    resource_id: str
    numa_id: str


@dataclass(frozen=True, slots=True)
class PrefixStatus:
    """Opaque, authorized prefix summary, not raw tokens or future trace data."""

    prefix_id: str
    location_id: str
    ready: bool


@dataclass(frozen=True, slots=True)
class InstanceLoad:
    instance_id: str
    prefill_queued_count: int
    decode_queued_count: int


@dataclass(frozen=True, slots=True)
class SLOSlack:
    request_id: str
    slack_ns: int  # Signed estimate; negative means the estimated SLO is missed.


@dataclass(frozen=True, slots=True)
class L0Bare:
    """Per relevant tier/subpool, as of the committed state at this tick."""

    occupied_bytes: Observed[int]
    free_pages: Observed[int]
    inflight_bytes: Observed[int]
    queued_count: Observed[int]
    generation: int


@dataclass(frozen=True, slots=True)
class L1State(L0Bare):
    state_occupancy: Observed[tuple[StateOccupancy, ...]]
    refcount_summary: Observed[tuple[RefcountBin, ...]]
    checkpoint_positions: Observed[tuple[CheckpointBin, ...]]
    reuse_distance_histogram: Observed[tuple[ReuseDistanceBin, ...]]


@dataclass(frozen=True, slots=True)
class L2Traffic(L1State):
    link_bandwidth: Observed[tuple[LinkBandwidth, ...]]
    traffic_by_plane_direction: Observed[tuple[TrafficBucket, ...]]
    hbm_contention: Observed[tuple[HBMContention, ...]]
    numa_ownership: Observed[tuple[NUMAOwnership, ...]]


@dataclass(frozen=True, slots=True)
class L3Full(L2Traffic):
    global_prefix_index: Observed[tuple[PrefixStatus, ...]]
    pd_instance_load: Observed[tuple[InstanceLoad, ...]]
    slo_slack: Observed[tuple[SLOSlack, ...]]
