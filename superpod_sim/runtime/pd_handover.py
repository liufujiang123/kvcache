"""Trusted P→D transaction; all payload movement uses the frozen CopyPlan."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import count

from ..frozen.engine_api import Completed, CopyHandle, CopyPlan, Phase
from ..truthstate.store import StateKey, TruthState


# This trigger is passed as a declared tag on each copy, not a bypass of C2.
_INTERNAL = "pd:internal_failure"


class HandoverStatus(str, Enum):
    IN_FLIGHT = "in_flight"
    WAITING_ACK = "waiting_ack"
    ABORTING = "aborting"
    ABORTED = "aborted"
    COMMITTED = "committed"


@dataclass(frozen=True, slots=True)
class ShardTransfer:
    source_key: StateKey
    target_key: StateKey
    plan: CopyPlan
    target_offset_bytes: int = 0
    source_offset_bytes: int = 0


@dataclass(frozen=True, slots=True)
class HandoverTicket:
    handover_id: str
    attempt: int


@dataclass(frozen=True, slots=True)
class HandoverAck:
    """Evidence from the target control path, bound to one attempt and manifest."""

    ticket: HandoverTicket
    target_owner: str
    target_keys: tuple[StateKey, ...]
    fences: tuple[tuple[CopyHandle, int], ...]


@dataclass(slots=True)
class _Attempt:
    ticket: HandoverTicket
    hold: object
    triggers: frozenset[str]
    on_ready: object
    on_commit: object
    on_abort: object
    parts: tuple[ShardTransfer, ...]
    limit: int
    status: HandoverStatus = HandoverStatus.IN_FLIGHT
    copies: list[CopyHandle] = field(default_factory=list)
    terminal: dict[CopyHandle, tuple[str, int]] = field(default_factory=dict)
    expected_ack: HandoverAck | None = None
    error: str | None = None


class PDHandover:
    """Move ownership as a unit, after the target ACKs every successful fence.

    Callbacks are synchronous trusted-event callbacks. The runtime should
    schedule actual target unpack/receipt work before acknowledging. The caller
    owns physical allocations, including freeing destinations on abort; the
    abort callback is called only after P1 releases every copy buffer.
    """

    def __init__(self, sim, store: TruthState):
        self.sim = sim
        self.store = store
        self._serials = count()
        self._latest: dict[str, HandoverTicket] = {}
        self._attempts: dict[HandoverTicket, _Attempt] = {}

    def _log(self, label, tx, **fields):
        self.sim.record.emit(self.sim.now_ns, label, handover=tx.ticket.handover_id,
                             attempt=tx.ticket.attempt, **fields)

    def _validate(self, parts, targets):
        if (not parts or not targets or any(not isinstance(k, StateKey) for k in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("an explicit, nonempty, unique target shard manifest is required")
        ranges = defaultdict(list)
        sources = {}
        def bundle_identity(k):
            return (k.model_version, k.sharing_domain, k.prefix_id)
        bundle = bundle_identity(targets[0])
        for part in parts:
            if not isinstance(part, ShardTransfer) or not isinstance(part.plan, CopyPlan):
                raise TypeError("ShardTransfer with a frozen CopyPlan is required")
            source, target, plan = part.source_key, part.target_key, part.plan
            if (not isinstance(source, StateKey) or not isinstance(target, StateKey)
                    or source.lineage != target.lineage
                    or bundle_identity(target) != bundle):
                raise ValueError("P/D lineage mismatch (model, domain, position or prefix)")
            if (source.location_id, target.location_id) != (plan.src, plan.dst):
                raise ValueError("copy endpoints must match the state shard locations")
            if (type(plan.bytes) is not int or plan.bytes < 1
                    or type(part.target_offset_bytes) is not int or part.target_offset_bytes < 0
                    or type(part.source_offset_bytes) is not int or part.source_offset_bytes < 0
                    or not isinstance(plan.cancel_on, tuple)
                    or any(not isinstance(tag, str) or not tag or tag == _INTERNAL
                           for tag in plan.cancel_on)):
                raise ValueError("invalid copy coverage or cancellation tags")
            snap = self.store.get(source)
            if snap.nbytes is not None and part.source_offset_bytes + plan.bytes > snap.nbytes:
                raise ValueError("copy exceeds source payload")
            sources[source] = None
            ranges[target].append((part.target_offset_bytes, part.target_offset_bytes + plan.bytes))
        if set(ranges) != set(targets) or set(sources).intersection(targets):
            raise ValueError("copy plan does not cover the target manifest or aliases a source key")
        # Pack/unpack plans may split a target among several source shards.
        for target in targets:
            end = 0
            for lo, hi in sorted(ranges[target]):
                if lo != end:
                    raise ValueError("target coverage has a gap or overlap")
                end = hi
            size = self.store.get(target).nbytes
            if size is not None and end != size:
                raise ValueError("copy plan does not cover the entire target payload")
        return tuple(sources)

    def start(self, handover_id: str, source_owner: str, target_owner: str,
              transfers, *, required_targets, on_ready=None, on_commit=None,
              on_abort=None, max_inflight: int | None = None) -> HandoverTicket:
        """Begin copies for an independent target manifest; issuer must be trusted."""
        if (any(not isinstance(s, str) or not s.strip()
                for s in (handover_id, source_owner, target_owner))
                or source_owner == target_owner):
            raise ValueError("P/D requires a handover ID and distinct owners")
        prior = self._latest.get(handover_id)
        if prior is not None and self.status(prior) not in (
            HandoverStatus.ABORTED, HandoverStatus.COMMITTED,
        ):
            raise ValueError("handover ID already has a live attempt")
        if any(cb is not None and not callable(cb) for cb in (on_ready, on_commit, on_abort)):
            raise TypeError("handover callbacks must be callable")
        parts, targets = tuple(transfers), tuple(required_targets)
        if max_inflight is not None and (type(max_inflight) is not int or max_inflight < 1):
            raise ValueError("maximum in-flight copies must be a positive integer")
        sources = self._validate(parts, targets)
        common_triggers = frozenset(parts[0].plan.cancel_on).intersection(
            *(part.plan.cancel_on for part in parts[1:]))
        hold = self.store._begin_handover(source_owner, target_owner, sources, targets)
        ticket = HandoverTicket(handover_id, next(self._serials))
        tx = _Attempt(ticket, hold, common_triggers, on_ready, on_commit, on_abort,
                      parts, max_inflight or len(parts))
        self._attempts[ticket], self._latest[handover_id] = tx, ticket
        self._log("pd_begin", tx, source=source_owner, target=target_owner, shards=len(targets))
        self._launch_more(tx)
        return ticket

    def _launch_more(self, tx):
        if tx.status is not HandoverStatus.IN_FLIGHT or tx.error is not None:
            return
        try:
            while (len(tx.copies) < len(tx.parts)
                   and len(tx.copies) - len(tx.terminal) < tx.limit):
                part = tx.parts[len(tx.copies)]
                authorized = replace(part.plan, cancel_on=(*part.plan.cancel_on, _INTERNAL))
                handle = self.sim.CopyAsync(authorized)
                tx.copies.append(handle)
                self.sim.when_copy_terminal(
                    handle, lambda status, tick, h=handle: self._terminal(tx, h, status, tick))
                allocations = tuple(s.allocation for s in (
                    self.store.get(part.source_key), self.store.get(part.target_key),
                ) if s.allocation is not None)
                self.sim.protect_copy_buffers(handle, allocations)
        except (ValueError, KeyError, MemoryError) as error:
            # A route rejected halfway through submission may leave earlier
            # handles pending. Drain those through the real C2 terminal path.
            tx.error = str(error)
            self.sim.soon(Phase.COMPLETE_RELEASE, lambda: self._effective_abort(tx, _INTERNAL))

    def status(self, ticket: HandoverTicket) -> HandoverStatus:
        return self._attempts[ticket].status

    def failure_reason(self, ticket: HandoverTicket) -> str | None:
        return self._attempts[ticket].error

    def abort(self, ticket: HandoverTicket, trigger: str, *, at_ns: int | None = None) -> bool:
        """Request whole-handover cancellation; accepted is not yet effective."""
        tx = self._attempts.get(ticket)
        if (tx is None or tx.status not in (HandoverStatus.IN_FLIGHT, HandoverStatus.WAITING_ACK)
                or trigger not in tx.triggers):
            return False
        def apply():
            if tx.status is HandoverStatus.WAITING_ACK:
                # No wire work remains. Delay the transaction abort to the
                # following phase so an already scheduled receipt completing
                # at this tick wins, even if its sequence number is later.
                self.sim.soon(Phase.ADMISSION, lambda: self._effective_abort(tx, trigger))
            else:
                self._effective_abort(tx, trigger)
        if at_ns is None:
            self.sim.soon(Phase.COMPLETE_RELEASE, apply)
        else:
            self.sim.schedule(at_ns, Phase.COMPLETE_RELEASE, apply)
        return True

    def _effective_abort(self, tx, trigger):
        if tx.status not in (HandoverStatus.IN_FLIGHT, HandoverStatus.WAITING_ACK):
            return
        tx.status = HandoverStatus.ABORTING
        if tx.error is None:
            tx.error = trigger
        self._log("pd_abort_begin", tx, reason=tx.error)
        for handle in tx.copies:
            if handle not in tx.terminal:
                self.sim.cancel_copy(handle, trigger)
        self._settle(tx)

    def _terminal(self, tx, handle, status, tick):
        tx.terminal[handle] = (status, tick)
        if status != "completed" and tx.status is HandoverStatus.IN_FLIGHT:
            tx.error = f"{handle} {status}"
            self._effective_abort(tx, _INTERNAL)
        else:
            self._launch_more(tx)
            self._settle(tx)

    def _settle(self, tx):
        if len(tx.terminal) != len(tx.copies):
            return
        if tx.status is HandoverStatus.ABORTING:
            self.store._finish_handover_wire(tx.hold)
            self.store._abort_handover(tx.hold)
            tx.expected_ack = None
            tx.status = HandoverStatus.ABORTED
            self._log("pd_aborted", tx, reason=tx.error)
            if tx.on_abort is not None:
                tx.on_abort(tx.ticket)
        elif tx.status is HandoverStatus.IN_FLIGHT:
            if (len(tx.copies) != len(tx.parts) or tx.error is not None
                    or any(tx.terminal[h][0] != "completed" for h in tx.copies)):
                return
            self.store._finish_handover_wire(tx.hold)
            fences = tuple((h, tx.terminal[h][1]) for h in tx.copies)
            tx.expected_ack = HandoverAck(tx.ticket, tx.hold.target_owner, tx.hold.targets, fences)
            tx.status = HandoverStatus.WAITING_ACK
            self._log("pd_waiting_ack", tx, shards=len(tx.hold.targets))
            if tx.on_ready is not None:
                tx.on_ready(tx.expected_ack)

    def acknowledge(self, ack: HandoverAck) -> bool:
        if not isinstance(ack, HandoverAck) or not isinstance(ack.ticket, HandoverTicket):
            return False
        tx = self._attempts.get(ack.ticket)
        if tx is None:
            return False
        if (self._latest.get(ack.ticket.handover_id) != ack.ticket
                or tx.status is not HandoverStatus.WAITING_ACK or ack != tx.expected_ack
                or any(self.sim.FenceState(handle) != Completed(tick)
                       for handle, tick in ack.fences)):
            self._log("pd_ack_rejected", tx)
            return False
        for handle, _ in ack.fences:
            self.sim.Publish(handle)
        self.store._commit_handover(tx.hold)
        tx.status = HandoverStatus.COMMITTED
        self._log("pd_committed", tx, target=ack.target_owner)
        if tx.on_commit is not None:
            tx.on_commit(tx.ticket)
        return True

    def assert_decode_ready(self, ticket: HandoverTicket) -> tuple[CopyHandle, ...]:
        tx = self._attempts.get(ticket)
        if tx is None or tx.status is not HandoverStatus.COMMITTED:
            raise AssertionError("P/D decode requires all shard fences and a validated target ACK")
        self.store.assert_ready(tx.hold.targets, owner=tx.hold.target_owner)
        return tuple(tx.copies)
