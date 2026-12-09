"""Engine-owned logical state. Never pass the ledger or its records to a policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

from ..frozen.engine_api import AllocationHandle, Lifecycle


@dataclass(frozen=True, slots=True)
class StateKey:
    model_version: str
    layout_version: str
    sharing_domain: str
    position_semantics: str
    prefix_id: str
    shard_id: str
    generation: int
    location_id: str

    def __post_init__(self):
        if any(not isinstance(s, str) or not s.strip() for s in (
            *self.lineage, self.layout_version, self.shard_id, self.location_id,
        )):
            raise ValueError("state identity fields must be nonempty strings")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("state generation must be a nonnegative integer")

    @property
    def lineage(self):
        """Logical content identity, excluding physical layout/rank/location."""
        return (self.model_version, self.sharing_domain, self.position_semantics, self.prefix_id)

    @property
    def identity(self):
        """Stable object identity; generations are monotonic within this scope."""
        return (*self.lineage, self.layout_version, self.shard_id, self.location_id)


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    key: StateKey
    owner: str | None
    lifecycle: Lifecycle
    allocation: AllocationHandle | None
    nbytes: int | None
    mutable: bool
    in_flight: bool
    pins: int


@dataclass(frozen=True, slots=True)
class StateLease:
    key: StateKey
    lease_id: int


@dataclass(slots=True)
class _State:
    owner: str | None
    allocation: AllocationHandle | None
    nbytes: int | None
    mutable: bool
    lifecycle: Lifecycle = Lifecycle.RESERVED
    leases: set[int] = field(default_factory=set)
    in_flight: bool = False
    handover: int | None = None


@dataclass(frozen=True, slots=True)
class _TransferHold:
    serial: int
    source_owner: str
    target_owner: str
    sources: tuple[StateKey, ...]
    targets: tuple[StateKey, ...]


class TruthState:
    """Four durable states, plus independent transfer and lease bookkeeping.

    The simulation event loop is the single writer. This ledger does not own
    physical allocation handles; the caller may release them after tombstoning.
    Prefix IDs are opaque content signatures asserted by the trusted runtime.
    """

    def __init__(self):
        self._states: dict[StateKey, _State] = {}
        self._generation: dict[tuple, int] = {}
        self._serials = count()
        self._holds: dict[int, _TransferHold] = {}

    def reserve(self, key: StateKey, owner: str, allocation: AllocationHandle | None = None,
                *, nbytes: int | None = None, mutable: bool = False) -> None:
        if not isinstance(key, StateKey) or not isinstance(owner, str) or not owner.strip():
            raise ValueError("a valid state key and owner are required")
        if allocation is not None and (not isinstance(allocation, str) or not allocation.strip()):
            raise ValueError("allocation handle must be nonempty")
        if nbytes is not None and (type(nbytes) is not int or nbytes < 1):
            raise ValueError("state payload size must be a positive integer")
        if type(mutable) is not bool:
            raise ValueError("mutable must be a boolean")
        prior = self._generation.get(key.identity)
        if prior is not None:
            if key.generation <= prior:
                raise ValueError("state generation must advance; tombstones never resurrect")
            old = StateKey(key.model_version, key.layout_version, key.sharing_domain,
                           key.position_semantics, key.prefix_id, key.shard_id, prior, key.location_id)
            if self._states[old].lifecycle is not Lifecycle.TOMBSTONE:
                raise ValueError("previous generation is still live")
        self._states[key] = _State(owner, allocation, nbytes, mutable)
        self._generation[key.identity] = key.generation

    def get(self, key: StateKey) -> StateSnapshot:
        state = self._states[key]
        # Reservation authority is not ownership of a published state.
        owner = state.owner if state.lifecycle is Lifecycle.READY else None
        return StateSnapshot(key, owner, state.lifecycle, state.allocation,
                             state.nbytes, state.mutable, state.in_flight,
                             len(state.leases) + int(state.handover is not None))

    def begin_write(self, key: StateKey) -> None:
        state = self._states[key]
        if state.lifecycle is not Lifecycle.RESERVED or state.handover is not None:
            raise ValueError("only a locally reserved state can begin writing")
        state.lifecycle = Lifecycle.WRITING

    def begin_update(self, key: StateKey) -> None:
        """Exclusive in-place update of an active state, never a checkpoint."""
        self.assert_ready((key,))
        state = self._states[key]
        if (not state.mutable or state.leases or state.in_flight or state.handover is not None):
            raise ValueError("in-place update requires an unpinned mutable state")
        state.lifecycle = Lifecycle.WRITING

    def complete_write(self, key: StateKey) -> None:
        """Publish local work from its trusted device-op completion callback."""
        state = self._states[key]
        if state.lifecycle is not Lifecycle.WRITING or state.handover is not None:
            raise ValueError("only a locally writing state can complete")
        state.lifecycle = Lifecycle.READY

    def assert_ready(self, keys, *, owner: str | None = None) -> None:
        for key in keys:
            state = self._states.get(key)
            if (state is None or state.owner is None or state.lifecycle is not Lifecycle.READY
                    or (owner is not None and state.owner != owner)):
                raise AssertionError("state is not ready for this owner")

    def pin(self, key: StateKey, *, owner: str | None = None) -> StateLease:
        self.assert_ready((key,), owner=owner)
        serial = next(self._serials)
        self._states[key].leases.add(serial)
        return StateLease(key, serial)

    def release(self, lease: StateLease) -> bool:
        if not isinstance(lease, StateLease):
            return False
        state = self._states.get(lease.key)
        if (state is None or self._generation.get(lease.key.identity) != lease.key.generation
                or lease.lease_id not in state.leases):
            return False
        state.leases.remove(lease.lease_id)
        return True

    def tombstone(self, key: StateKey) -> None:
        state = self._states[key]
        if state.leases or state.in_flight or state.handover is not None:
            raise ValueError("cannot reclaim a pinned or in-flight state")
        if state.lifecycle is Lifecycle.WRITING:
            raise ValueError("local writers must drain before explicit abort")
        self._retire(state)

    def abort_write(self, key: StateKey) -> None:
        """Trusted local failure path: no writer may still be using the buffer."""
        state = self._states[key]
        if (state.lifecycle is not Lifecycle.WRITING or state.leases
                or state.in_flight or state.handover is not None):
            raise ValueError("only an unheld local writer can abort")
        self._retire(state)

    @staticmethod
    def _retire(state):
        state.lifecycle = Lifecycle.TOMBSTONE
        state.owner = None
        state.allocation = None

    def _begin_handover(self, source_owner, target_owner, sources, targets) -> _TransferHold:
        """Atomically install one exclusive handover hold per key."""
        self.assert_ready(sources, owner=source_owner)
        left = [self._states[key] for key in sources]
        right = [self._states[key] for key in targets]
        if (any(s.handover is not None for s in left)
                or any(s.lifecycle is not Lifecycle.RESERVED or s.owner != target_owner
                       or s.handover is not None for s in right)):
            raise ValueError("source already transferring or destination not exclusively reserved")
        serial = next(self._serials)
        hold = _TransferHold(serial, source_owner, target_owner, sources, targets)
        self._holds[serial] = hold
        for state in left + right:
            state.handover = serial
            state.in_flight = True
        for state in right:
            state.lifecycle = Lifecycle.WRITING
        return hold

    def _held(self, hold):
        if self._holds.get(hold.serial) is not hold:
            raise AssertionError("stale handover hold")
        sources = tuple(self._states[key] for key in hold.sources)
        targets = tuple(self._states[key] for key in hold.targets)
        if (any(s.handover != hold.serial or s.lifecycle is not Lifecycle.READY
                or s.owner != hold.source_owner for s in sources)
                or any(s.handover != hold.serial or s.lifecycle is not Lifecycle.WRITING
                       or s.owner != hold.target_owner for s in targets)):
            raise AssertionError("handover key/generation/owner changed under its hold")
        return sources, targets

    def _finish_handover_wire(self, hold):
        sources, targets = self._held(hold)
        for state in sources + targets:
            state.in_flight = False

    def _commit_handover(self, hold):
        sources, targets = self._held(hold)
        if any(s.in_flight for s in sources + targets):
            raise AssertionError("cannot commit in-flight state")
        del self._holds[hold.serial]
        for state in sources:
            state.owner = None
            state.handover = None
        for state in targets:
            state.lifecycle = Lifecycle.READY
            state.handover = None

    def _abort_handover(self, hold):
        sources, targets = self._held(hold)
        if any(s.in_flight for s in sources + targets):
            raise AssertionError("cannot release while copies are in flight")
        del self._holds[hold.serial]
        for state in sources:
            state.handover = None
        for state in targets:
            state.handover = None
            self._retire(state)
