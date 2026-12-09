"""Abstract P0 contracts: no event loop, allocator, or bandwidth solver."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import NewType, Protocol, TypeVar

from .views import L0Bare


class Phase(IntEnum):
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


OperationId = NewType("OperationId", str)
ResourceId = NewType("ResourceId", str)
EndpointId = NewType("EndpointId", str)
CancellationTrigger = NewType("CancellationTrigger", str)
MemoryKind = NewType("MemoryKind", str)
CopyHandle = NewType("CopyHandle", str)
AllocationHandle = NewType("AllocationHandle", str)


@dataclass(frozen=True, slots=True)
class Operation:
    operation_id: OperationId
    kind: OperationKind
    predecessors: tuple[OperationId, ...]
    resources: tuple[ResourceId, ...]
    cancel_on: tuple[CancellationTrigger, ...]  # Empty means non-cancellable.


@dataclass(frozen=True, slots=True)
class CopyPlan:
    src: EndpointId
    dst: EndpointId
    bytes: int
    priority: int
    cancel_on: tuple[CancellationTrigger, ...]


# Nominal extension points. The draft does not freeze their payload fields.
# Their concrete payloads are the responsibility of the later phases.
class AllocationDemand:
    __slots__ = ()


class Grant:
    __slots__ = ()


class Wait:
    __slots__ = ()


class ReclaimPlan:
    __slots__ = ()


class StateCandidate:
    __slots__ = ()


class StateDeadline:
    __slots__ = ()


class RouteCandidate:
    __slots__ = ()


class TransferPlan:
    __slots__ = ()


class ArrivedRequest:
    __slots__ = ()


class ReadyBundle:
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
        """Submit the only physical-byte-moving primitive."""
        raise NotImplementedError

    @abstractmethod
    def Fence(self, h: CopyHandle) -> int:
        """Observe actual completion tick (ns), not a prediction.

        Behaviour for a handle that has not completed is pending T1 review.
        """
        raise NotImplementedError

    @abstractmethod
    def Publish(self, handle: CopyHandle) -> None:
        """Publish only after the completion fence; otherwise reject."""
        raise NotImplementedError

    @abstractmethod
    def Alloc(self, kind: MemoryKind, bytes: int, align: int) -> AllocationHandle:
        """Reserve capacity, with DMA acquisition deferred to copy launch.

        Capacity versus descriptor semantics are pending T1 review.
        """
        raise NotImplementedError

    @abstractmethod
    def Reclaim(self, plan: ReclaimPlan) -> None:
        """Execute only the engine-validated dependency closure."""
        raise NotImplementedError
