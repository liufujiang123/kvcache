"""P4 proposal and observation types; the T1 nominal contracts remain unchanged."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..frozen import engine_api as frozen


@dataclass(frozen=True, slots=True)
class LocalReadyEntry:
    """A current Full-KV local match, not evidence of usable recurrent state."""
    bundle_id: str
    prefix_tokens: int


@dataclass(frozen=True, slots=True)
class RouteInfo:
    """Fabric-issued binding; bandwidth is conservative payload B/s, not peak."""
    route_token: frozen.RouteToken
    plane: str
    direction: str
    conservative_bw: int


class WaitReason(StrEnum):
    CAPACITY = "capacity"
    DEPENDENCY = "dependency"
    POLICY_BUDGET = "policy_budget"


@dataclass(frozen=True, slots=True)
class Grant(frozen.Grant):
    """Accept the exact current allocation demand, with no overrides."""


@dataclass(frozen=True, slots=True)
class Wait(frozen.Wait):
    reason: WaitReason | None = None


@dataclass(frozen=True, slots=True)
class ReclaimPlan(frozen.ReclaimPlan):
    target_bytes: int
    state_kind: str | None = None


@dataclass(frozen=True, slots=True)
class TransferEntry:
    state_id: str
    route_token: frozen.RouteToken


@dataclass(frozen=True, slots=True)
class TransferPlan(frozen.TransferPlan):
    entries: tuple[TransferEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class RestorePlan(frozen.RestorePlan):
    bundle_id: str | None = None
