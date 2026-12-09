"""P3 trusted issuer for the frozen T1 policy arguments (B0-09).

The serving runtime owns admission and the candidate scopes. Only fresh frozen
records reach the policy; neither this issuer nor the kernel is a policy input.
This is a value boundary, not a Python sandbox or an action executor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from ..frozen import engine_api as api
from ..frozen import views as v

if TYPE_CHECKING:
    from ..simkernel.kernel import SimKernel


_VIEW_TYPES = {
    "L0_bare": v.L0Bare,
    "L1_state": v.L1State,
    "L2_traffic": v.L2Traffic,
    "L3_full": v.L3Full,
}
_LEVEL = {name: depth for depth, name in enumerate(_VIEW_TYPES)}
_SCOPE_FIELDS = (
    {"generation", "window_ns", "page_bytes", "pools", "slots", "inflight_resources"},
    {"state", "refs", "checkpoints", "completed_reuse"},
    {"traffic_resources", "hbm_devices", "numa"},
    {"ready_prefixes", "instances", "slo"},
)
_SCOPE_DEPTH = {key: depth for depth, keys in enumerate(_SCOPE_FIELDS) for key in keys}

# Slot/frozen restrict ordinary writes but do not validate constructor inputs.
# Check scalar leaves to exclude a mutable or rich object in a frozen shell.
_RECORD_LEAVES = {
    api.AllocationDemand: (str, int, int),
    api.StateCandidate: (str,),
    api.StateDeadline: (str, int),
    api.ArrivedRequest: (str, int, int),
    api.ReadyBundle: (str, int),
    v.StateOccupancy: (str, int),
    v.RefcountBin: (int, int),
    v.CheckpointBin: (int, int),
    v.ReuseDistanceBin: (int, (int, type(None)), int),
    v.NUMAOwnership: (str, str),
    v.PrefixStatus: (str, str, bool),
    v.InstanceLoad: (str, int, int),
    v.SLOSlack: (str, int),
}
_RECORD_SCOPES = {
    "state": v.StateOccupancy,
    "refs": v.RefcountBin,
    "checkpoints": v.CheckpointBin,
    "completed_reuse": v.ReuseDistanceBin,
    "numa": v.NUMAOwnership,
    "ready_prefixes": v.PrefixStatus,
    "instances": v.InstanceLoad,
    "slo": v.SLOSlack,
}


def _copy_record(row, cls):
    if type(row) is not cls:
        raise TypeError(f"expected exactly {cls.__name__}")
    values = tuple(getattr(row, f.name) for f in fields(cls))
    for f, value, allowed in zip(fields(cls), values, _RECORD_LEAVES[cls], strict=True):
        if type(value) not in (allowed if type(allowed) is tuple else (allowed,)):
            raise TypeError(f"invalid scalar for {cls.__name__}.{f.name}")
    return cls(*values)


def _scoped_records(rows, cls, key):
    result = tuple(sorted((_copy_record(row, cls) for row in rows), key=key))
    if len({key(r) for r in result}) != len(result):
        raise ValueError(f"duplicate {cls.__name__} identifier")
    return result


@dataclass(frozen=True, slots=True)
class RouteVerdict:
    """Read-only result for trusted runtime, not an extension to RouteCandidate."""

    allowed: bool
    reason: str


def _route_available(sim: SimKernel, route) -> bool:
    return not any(name in sim.stream.disabled for leg in route.legs for name, _ in leg.demand)


def authorize_copy_route(sim: SimKernel, *, route_token: api.RouteToken,
                         src: api.EndpointId, dst: api.EndpointId,
                         mode: api.CopyMode) -> RouteVerdict:
    """Check an already selected route without creating a token or submitting work.

    A positive verdict is a point-in-time check, not a grant to bypass
    `CopyAsync`, which still validates at submission.
    """
    if any(type(x) is not str for x in (route_token, src, dst)) or type(mode) is not api.CopyMode:
        raise TypeError("a concrete frozen-token endpoint and mode triple is required")
    route = sim.transfers.routes.get(route_token)
    if route is None:
        return RouteVerdict(False, "unknown_route")
    if (route.src, route.dst, route.mode) != (src, dst, mode):
        return RouteVerdict(False, "endpoint_or_mode_mismatch")
    if not _route_available(sim, route):
        return RouteVerdict(False, "route_unavailable")
    return RouteVerdict(True, "allow")


@dataclass(frozen=True, slots=True)
class PolicyArgumentIssuer:
    """Bind a plugin's declared tier before invoking its frozen interface.

    `view_scopes`, state IDs, known deadlines, and route tokens must come from
    the current invocation's trusted runtime scope, not a policy or trace
    prediction. `ready_for` must query present TruthState for a particular
    arrived request, including compatibility, lifecycle and current generation.
    These callbacks/mappings never cross the plugin boundary.

    Calls are synchronous so snapshots are read at the decision tick. Serving
    schedules the call using the existing policy CPU stage. Return values are
    not applied; interpreting actionable payloads requires P4 approval.
    """

    sim: SimKernel
    tier: str
    ready_for: Callable[[api.ArrivedRequest], tuple[api.ReadyBundle, ...]] | None = None

    def __post_init__(self) -> None:
        if type(self.tier) is not str or self.tier not in _VIEW_TYPES:
            raise ValueError("declare one of the four T1 policy tiers")

    def _view(self, view_scopes: Mapping[str, object] | None) -> v.L0Bare:
        data = {"generation": 0, "window_ns": self.sim.record.telemetry_window_ns}
        for key, value in (view_scopes.items() if view_scopes is not None else ()):
            if type(key) is not str or key not in _SCOPE_DEPTH:
                raise ValueError(f"unknown policy view scope {key!r}")
            if _SCOPE_DEPTH[key] > _LEVEL[self.tier]:
                continue
            if key in _RECORD_SCOPES:
                value = tuple(_copy_record(row, _RECORD_SCOPES[key]) for row in value)
            elif key in {"generation", "window_ns", "page_bytes"}:
                if type(value) is not int or value < (0 if key == "generation" else 1):
                    raise ValueError(f"invalid {key}")
            elif key == "hbm_devices":
                value = tuple(value)
                if any(type(pair) is not tuple or len(pair) != 2
                       or any(type(member) is not str for member in pair) for pair in value):
                    raise TypeError("hbm_devices must be (resource_id, device_id) pairs")
            else:
                if isinstance(value, (str, bytes)):
                    raise TypeError(f"{key} must be scoped identifiers, not a string")
                value = tuple(value)
                if any(type(item) is not str for item in value):
                    raise TypeError(f"{key} must be scoped string identifiers")
            data[key] = value
        snapshot = self.sim.view(self.tier, **data)
        if type(snapshot) is not _VIEW_TYPES[self.tier]:
            raise AssertionError("the exact signed class must match the declared tier")
        return snapshot

    def _routes(self, tokens: tuple[api.RouteToken, ...]) -> tuple[api.RouteCandidate, ...]:
        # L0/L1 get neither route topology nor the count, order, or existence
        # of alternatives. Their trusted executor can still use the same backend.
        if _LEVEL[self.tier] < 2:
            return ()
        if isinstance(tokens, (str, bytes)):
            raise TypeError("route_tokens must be scoped fabric handle values, not a string")
        values = tuple(tokens)
        if any(type(t) is not str for t in values):
            raise TypeError("route candidates must be opaque fabric handles")
        installed = self.sim.transfers.routes
        return tuple(api.RouteCandidate(token) for token in sorted(set(values))
                     if token in installed and _route_available(self.sim, installed[token]))

    def allocate(self, policy: api.AllocationPolicy, demand: api.AllocationDemand, *,
                 view_scopes: Mapping[str, object] | None = None) -> api.Grant | api.Wait | api.ReclaimPlan:
        demand = _copy_record(demand, api.AllocationDemand)
        if not demand.kind or min(demand.bytes, demand.align) < 1:
            raise ValueError("invalid allocation demand")
        return policy.allocate(demand, self._view(view_scopes))

    def place(self, policy: api.PlacementPolicy, states: tuple[api.StateCandidate, ...], *,
              deadlines: tuple[api.StateDeadline, ...] = (),
              route_tokens: tuple[api.RouteToken, ...] = (),
              view_scopes: Mapping[str, object] | None = None) -> api.TransferPlan:
        states = _scoped_records(states, api.StateCandidate, lambda x: x.state_id)
        if _LEVEL[self.tier] < 2:
            visible_deadlines = ()
        else:
            scope = {row.state_id for row in states}
            visible_deadlines = tuple(
                row for row in _scoped_records(deadlines, api.StateDeadline, lambda x: x.state_id)
                if row.state_id in scope
            )
            if any(row.deadline_ns < 0 for row in visible_deadlines):
                raise ValueError("authorized deadline must be a nonnegative ns tick")
        return policy.place(states, visible_deadlines, self._routes(route_tokens), self._view(view_scopes))

    def select_prefix(self, policy: api.PrefixPolicy, request: api.ArrivedRequest, *,
                      ready_bundles: tuple[api.ReadyBundle, ...] = (),
                      route_tokens: tuple[api.RouteToken, ...] = (),
                      view_scopes: Mapping[str, object] | None = None) -> api.RestorePlan:
        request = _copy_record(request, api.ArrivedRequest)
        if not request.request_id or request.input_tokens < 0 or not 0 <= request.arrival_ns <= self.sim.now_ns:
            raise ValueError("request has not arrived or has invalid authorized metadata")
        visible_bundles = ()
        if _LEVEL[self.tier] == 3 and ready_bundles:
            if self.ready_for is None:
                raise ValueError("ready bundles require a current request-scoped readiness source")
            eligible = set(_scoped_records(self.ready_for(request), api.ReadyBundle, lambda x: x.bundle_id))
            visible_bundles = tuple(
                row for row in _scoped_records(ready_bundles, api.ReadyBundle, lambda x: x.bundle_id)
                if row in eligible and 0 <= row.prefix_tokens <= request.input_tokens
            )
        return policy.select_prefix(request, visible_bundles, self._routes(route_tokens), self._view(view_scopes))
