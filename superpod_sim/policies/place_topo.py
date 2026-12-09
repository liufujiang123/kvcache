"""Scoped placement proposals, never copy execution or truth-clock prediction.

Select a PUBLIC per-operator calibration class before a run. A call is for a
homogeneous logical unit and one directed operation with interchangeable legal
routes. Do not pass per-object private state or encode it in candidate IDs.
An active recurrent update is never scheduled for a cache move. Demand fetch,
pressure-driven writeout and optional early fetch are separate invocations.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..frozen.engine_api import StateCandidate, StateDeadline
from ..frozen.views import L1State, L2Traffic
from .contracts import RouteInfo, TransferEntry, TransferPlan
from .static_queue import PPM, finish_estimate_ns, reuse_ppm

# Checked against the *declared* tiers; inheritance never raises permission.
DECLARED_TIERS = {"BlindPlacement": "L1_state", "TopologyPlacement": "L2_traffic"}


@dataclass(frozen=True, slots=True)
class PlacementConfig:
    """Synthetic PUBLIC step/size class, not an engine record or future trace.

    unit_bytes: estimated bytes per logical object; startup_ns: cold cost.
    recompute_ns: alternative on-demand cost per object.
    restore_prior_ns: estimated future readback cost used ONLY for writeout;
    a write route does not imply a reverse route with symmetric bandwidth.
    pressure_relief_ns: configured value of freeing one logical unit.
    """
    state_kind: str = "history_kv"
    operation: str = "demand"
    unit_bytes: int = 65536
    recompute_ns: int = 10_000_000
    startup_ns: int = 0
    restore_prior_ns: int = 200_000
    pressure_relief_ns: int = 0
    low_watermark_pages: int = 1
    prior_reuse_ppm: int = 500_000
    horizon_requests: int = 8
    prefetch: bool = False

    def __post_init__(self):
        if self.state_kind not in {"active_state", "history_kv", "checkpoint", "sparse_index",
                                   "sparse_hot_kv"} or self.operation not in {"demand", "offload", "prefetch"}:
            raise ValueError("unknown public step class/operation")
        if self.unit_bytes < 1 or min(self.recompute_ns, self.startup_ns, self.restore_prior_ns,
                                      self.pressure_relief_ns, self.low_watermark_pages,
                                      self.horizon_requests) < 0 or not 0 <= self.prior_reuse_ppm <= PPM:
            raise ValueError("invalid public byte/ns/page/frequency parameter")


def _eligible(cfg: PlacementConfig, views: L1State) -> bool:
    if cfg.state_kind == "active_state":
        return False
    if cfg.operation == "prefetch":
        return cfg.prefetch
    return cfg.operation != "offload" or views.free_pages.value <= cfg.low_watermark_pages


@dataclass(frozen=True, slots=True)
class BlindPlacement:
    """L1: cannot name a token. Trusted default executor uses the SAME backend.

    default_candidates returns IDs only, never a route choice. Empty place()
    is not an executable copy authorization. The trusted blind adapter must
    bind an engine-configured default route and validate the resulting proposal.
    """
    config: PlacementConfig = PlacementConfig()
    tier = "L1_state"

    def default_candidates(self, states: tuple[StateCandidate, ...],
                           views: L1State) -> tuple[str, ...]:
        if not _eligible(self.config, views):
            return ()
        return tuple(s.state_id for s in states)

    def place(self, states, deadlines, routes, views) -> TransferPlan:
        return TransferPlan()


@dataclass(frozen=True, slots=True)
class TopologyPlacement:
    """L2: route score uses granted direction, plane, bytes/s, committed load.

    No topology lookup and no parsing or lexical ranking of identity tokens.
    For a real tie, keep issuer order; this tie-break is not policy benefit.
    """
    config: PlacementConfig = PlacementConfig()
    tier = "L2_traffic"

    def place(self, states: tuple[StateCandidate, ...], deadlines: tuple[StateDeadline, ...],
              routes: tuple[RouteInfo, ...], views: L2Traffic) -> TransferPlan:
        cfg = self.config
        if not states or not routes or not _eligible(cfg, views):
            return TransferPlan()
        p = reuse_ppm(views.reuse_distance_histogram.value, cfg.horizon_requests,
                      cfg.prior_reuse_ppm)
        # Only current scoped observations. Distinct directions on one plane do
        # not alias. Multiple in-window buckets for a pair contribute bytes.
        load = {}
        for bucket in views.traffic_by_plane_direction.value:
            key = (bucket.plane_id, bucket.direction)
            load[key] = load.get(key, 0) + bucket.inflight_bytes
        latest = {d.state_id: d.deadline_ns for d in deadlines}
        now = views.traffic_by_plane_direction.window.end_ns
        # Stable arrival/issuer order for equal deadlines; never decode an ID.
        order = sorted(states, key=lambda s: (s.state_id not in latest, latest.get(s.state_id, 0)))
        result = []
        for state in order:
            if cfg.operation == "prefetch" and state.state_id not in latest:
                continue  # no known use deadline; do not pull speculatively
            best = None
            duration = None
            for route in routes:
                if route.conservative_bw <= 0:
                    continue
                queued = load.get((route.plane, route.direction), 0)
                estimate = finish_estimate_ns(cfg.unit_bytes, queued, route.conservative_bw, cfg.startup_ns)
                if duration is None or estimate < duration:
                    best, duration = route, estimate
            if best is None:
                continue
            if state.state_id in latest and now + duration > latest[state.state_id]:
                continue
            if cfg.operation == "offload":
                net = cfg.pressure_relief_ns * PPM + p * (cfg.recompute_ns - cfg.restore_prior_ns)
            elif cfg.operation == "prefetch":
                net = p * cfg.recompute_ns
            else:
                net = cfg.recompute_ns * PPM
            if duration * PPM >= net:
                continue   # on a tie keep local / recompute / suppress speculation
            result.append(TransferEntry(state.state_id, best.route_token))
            key = (best.plane, best.direction)
            load[key] = load.get(key, 0) + cfg.unit_bytes
        return TransferPlan(tuple(result))
