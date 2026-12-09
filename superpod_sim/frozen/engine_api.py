"""T1-confirmed P0 v1.0 contracts. No execution, allocator, or solver.

P1 fairness is lexicographic maximization of the sorted normalized rate
vector x_f/w_f subject to resource capacities, using weighted progressive
filling, not a weighted-sum throughput LP. Replay charges virtual CPU cost
from a fixed model; real wall-clock samples never enter canonical records.

Historical draft shape: `Fence(h: CopyHandle) -> int`. It is not part of the
active EngineAPI; use OnComplete and FenceState.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Callable, NewType, Protocol, TypeAlias, TypeVar

from .views import L0Bare


class Phase(IntEnum):
    """One ordered COMPLETE/RELEASE phase, then admission, decision, launch.

    No earlier-phase scheduling at the same tick. A side-effect-free,
    zero-duration no-op may settle in place; resource-consuming zero-duration
    work instead advances by one tick.
    """

    COMPLETE_RELEASE = 0
    ADMISSION = 1
    DECISION = 2
    LAUNCH = 3


@dataclass(frozen=True, slots=True, order=True)
class EventKey:
    tick_ns: int
    phase: Phase
    seq: int


class OperationKind(Enum):
    """Operation kinds recorded in the event log.

    ``FENCE`` is an event-log operation record kind, not a runtime API.
    Query completion with ``EngineAPI.FenceState`` and subscribe with
    ``EngineAPI.OnComplete``. Neither API is the ``FENCE`` record kind.
    """

    CPU_TASK = "CpuTask"
    OP = "Op"
    COPY = "Copy"
    COLLECTIVE = "Collective"
    ALLOC = "Alloc"
    FREE = "Free"
    FENCE = "Fence"
    PUBLISH = "Publish"
    COMMIT = "Commit"
    ABORT = "Abort"


class CopyMode(Enum):
    LOCAL = "local"
    REGISTERED_ASYNC = "registered_async"
    DEVICE_INITIATED = "device_initiated"
    MAPPED_REMOTE = "mapped_remote"
    STAGED = "staged"


class Lifecycle(Enum):
    """P3 durable states. In-flight is a transfer flag; pinned is a lease count.

    Both flags are orthogonal to lifecycle (a ready object can be pinned or
    in-flight). Lease release is generation-safe: an old lease cannot release
    a new generation's object. P0 has no state store or lease implementation.
    """

    RESERVED = "reserved"
    WRITING = "writing"
    READY = "ready"
    TOMBSTONE = "tombstone"


OperationId = NewType("OperationId", str)
ResourceId = NewType("ResourceId", str)
EndpointId = NewType("EndpointId", str)
CancellationTrigger = NewType("CancellationTrigger", str)
MemoryKind = NewType("MemoryKind", str)
CopyHandle = NewType("CopyHandle", str)
AllocationHandle = NewType("AllocationHandle", str)
# Opaque fabric-issued value. Constructing a Python value does not authorize it.
RouteToken = NewType("RouteToken", str)


@dataclass(frozen=True, slots=True)
class Operation:
    operation_id: OperationId
    kind: OperationKind
    predecessors: tuple[OperationId, ...]
    resources: tuple[ResourceId, ...]
    cancel_on: tuple[CancellationTrigger, ...]  # Empty means non-cancellable.


@dataclass(frozen=True, slots=True)
class CopyPlan:
    """All seven fields are mandatory, including mode and fabric-issued token."""

    src: EndpointId
    dst: EndpointId
    bytes: int
    priority: int
    cancel_on: tuple[CancellationTrigger, ...]
    route_token: RouteToken
    mode: CopyMode


@dataclass(frozen=True, slots=True)
class Pending:
    """Successful completion has not been observed; has no time estimate."""


@dataclass(frozen=True, slots=True)
class Completed:
    """Successful completion at an actual simulated tick in nanoseconds."""

    tick_ns: int


FenceState: TypeAlias = Pending | Completed
CompletionCallback: TypeAlias = Callable[[int], None]


# Policy inputs are deliberately narrow, immutable values, never engine
# objects. The caller must enforce the authorized tier and scope for each
# argument as well as for views. No future trace data or extra global metadata.


@dataclass(frozen=True, slots=True)
class AllocationDemand:
    """Already-present local/scoped allocation demand; sizes in bytes."""

    kind: MemoryKind
    bytes: int
    align: int


@dataclass(frozen=True, slots=True)
class StateCandidate:
    """Opaque identifier visible to this policy invocation."""

    state_id: str


@dataclass(frozen=True, slots=True)
class StateDeadline:
    """Authorized deadline known now, not a future event trace."""

    state_id: str
    deadline_ns: int


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    """Authorized fabric token only; never the topology's raw path."""

    route_token: RouteToken


@dataclass(frozen=True, slots=True)
class ArrivedRequest:
    """Authorized snapshot of a request that has already arrived."""

    request_id: str
    arrival_ns: int
    input_tokens: int


@dataclass(frozen=True, slots=True)
class ReadyBundle:
    """An already-ready candidate scoped to this request and policy tier."""

    bundle_id: str
    prefix_tokens: int


# Policy proposal payloads are not frozen in P0. These nominal extension
# points cannot be used to mutate the engine before validation.
class Grant:
    __slots__ = ()


class Wait:
    __slots__ = ()


class ReclaimPlan:
    __slots__ = ()


class TransferPlan:
    __slots__ = ()


class RestorePlan:
    __slots__ = ()


View = TypeVar("View", bound=L0Bare, contravariant=True)


class AllocationPolicy(Protocol[View]):
    def allocate(
        self, demand: AllocationDemand, views: View
    ) -> Grant | Wait | ReclaimPlan: ...


class PlacementPolicy(Protocol[View]):
    def place(
        self,
        states: tuple[StateCandidate, ...],
        deadlines: tuple[StateDeadline, ...],
        routes: tuple[RouteCandidate, ...],
        views: View,
    ) -> TransferPlan: ...


class PrefixPolicy(Protocol[View]):
    def select_prefix(
        self,
        request: ArrivedRequest,
        ready_bundles: tuple[ReadyBundle, ...],
        routes: tuple[RouteCandidate, ...],
        views: View,
    ) -> RestorePlan: ...


class EngineAPI(ABC):
    """Only the engine may mutate resource/state ledgers."""

    @abstractmethod
    def CopyAsync(self, plan: CopyPlan) -> CopyHandle:
        """Unique copy entry. Validate fabric token against endpoints and mode.

        Descriptors are acquired at launch subject to this copy's dependencies;
        a shortage queues the copy without preempting or blocking allocation.
        """
        raise NotImplementedError

    @abstractmethod
    def OnComplete(self, h: CopyHandle, cb: CompletionCallback) -> None:
        """Register a callback receiving the actual successful completion tick."""
        raise NotImplementedError

    @abstractmethod
    def FenceState(self, h: CopyHandle) -> FenceState:
        """Return Pending or Completed(actual tick); never predict completion."""
        raise NotImplementedError

    @abstractmethod
    def Publish(self, handle: CopyHandle) -> None:
        """Publishing before successful completion violates the invariant."""
        raise NotImplementedError

    @abstractmethod
    def Alloc(self, kind: MemoryKind, bytes: int, align: int) -> AllocationHandle:
        """Reserve only aligned byte capacity, respecting pinned pages."""
        raise NotImplementedError

    @abstractmethod
    def Reclaim(self, plan: ReclaimPlan) -> None:
        """Execute only the engine-validated dependency closure."""
        raise NotImplementedError
