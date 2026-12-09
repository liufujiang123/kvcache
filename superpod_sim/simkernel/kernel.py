"""Deterministic integer-nanosecond event kernel."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from random import Random

from ..frozen.engine_api import (
    AllocationHandle, Completed, EngineAPI, EventKey, Pending, Phase, ReclaimPlan,
)
from .record import Recorder
from .resources import ResourceLedger
from .stream_model import StreamModel, demand_tuple
from .transfers import Transfers


@dataclass(slots=True)
class _Job:
    claims: tuple
    launch: object
    rejected: object
    label: str
    request: str | None
    since: int
    admitted: bool = False


class SimKernel(EngineAPI):
    def __init__(self, *, seed=0, config=None, keep_events=True, strategy_cost_ns=1000,
                 batch_launches=True):
        if type(strategy_cost_ns) is not int or strategy_cost_ns < 1:
            raise ValueError("default strategy cost must be positive integer ns")
        self.now_ns, self.random = 0, Random(seed)
        self.default_strategy_cost_ns = strategy_cost_ns
        self.record = Recorder(seed, config, keep_events)
        self.resources = ResourceLedger()
        self.stream = StreamModel(self, batch_launches)
        self.transfers = Transfers(self)
        self._events, self._jobs, self._waiting = [], {}, {}
        self._seq, self._tickets = count(), count()
        self._last = None
        self._running, self._drain_pending = False, False
        self.events_executed = self.events_skipped = 0

    def schedule(self, tick_ns, phase, callback, *, live=None):
        if type(tick_ns) is not int or tick_ns < self.now_ns:
            raise ValueError("cannot schedule in the past; ticks must be integers")
        phase = Phase(phase)
        if self._last is not None and self._last.tick_ns == tick_ns and phase < self._last.phase:
            raise ValueError("cannot rewind an earlier phase within the same tick")
        key = EventKey(tick_ns, phase, next(self._seq))
        heappush(self._events, (key, callback, live))
        return key

    def soon(self, phase, callback):
        rewind = self._last is not None and self._last.tick_ns == self.now_ns and phase < self._last.phase
        return self.schedule(self.now_ns + int(rewind), phase, callback)

    def run(self, until_ns=None):
        if self._running:
            raise RuntimeError("nested run")
        if until_ns is not None and (type(until_ns) is not int or until_ns < self.now_ns):
            raise ValueError("invalid virtual horizon")
        self._running = True
        try:
            while self._events and (until_ns is None or self._events[0][0].tick_ns <= until_ns):
                key, callback, live = heappop(self._events)
                if live is None or live():
                    assert self._last is None or self._last < key
                    self._last = key
                    self.now_ns = key.tick_ns
                    self.events_executed += 1
                    self.record.emit(self.now_ns, "dispatch", phase=key.phase.value, seq=key.seq)
                    callback()
                else:
                    self.events_skipped += 1
                next_key = self._events[0][0] if self._events else None
                if next_key is None or (next_key.tick_ns, next_key.phase) != (key.tick_ns, key.phase):
                    self.stream.flush()
            if until_ns is not None:
                self.now_ns = until_ns
            self.stream.measure()
        finally:
            self._running = False
        return self.now_ns

    def add_bandwidth(self, resource_id, capacity_Bps, *, kind="link", direction="n/a", plane=None):
        self.resources.add_bandwidth(resource_id, capacity_Bps, kind, direction, plane)

    def add_memory(self, pool_id, capacity_bytes, *, reserved_bytes=0, kind=None):
        self.resources.add_memory(pool_id, capacity_bytes, reserved_bytes, kind)

    def add_slots(self, pool_id, count, *, queue_depth=None):
        self.resources.add_slots(pool_id, count, queue_depth)

    def register_route(self, route):
        self.transfers.register(route)

    def set_bandwidth_available(self, resource_id, available):
        if resource_id not in self.resources.bandwidth or type(available) is not bool:
            raise ValueError("invalid bandwidth resource or availability")
        return self.soon(Phase.COMPLETE_RELEASE, lambda: self.stream.set_available(resource_id, available))

    def request_slots(self, claims, launch, *, label, request=None, rejected=None):
        ticket = next(self._tickets)
        job = _Job(self.resources.normalize_claims(claims), launch, rejected,
                   label, request, self.now_ns)
        self._jobs[ticket] = job
        self.soon(Phase.ADMISSION, lambda: self._admit(ticket))
        return ticket

    def _admit(self, ticket):
        job = self._jobs.get(ticket)
        if job is None:
            return
        competing = {r for waiting in self._waiting.values() for r, _ in waiting.claims}
        if self.resources.available(job.claims) and competing.isdisjoint(r for r, _ in job.claims):
            self._grant(ticket, job)
            return
        try:
            self.resources.queue(job.claims, 1)
        except BufferError as error:
            del self._jobs[ticket]
            self.record.emit(self.now_ns, "queue_rejected", stage=job.label, request=job.request)
            if job.rejected is not None:
                job.rejected(error)
            else:
                raise
            return
        self._waiting[ticket] = job

    def _grant(self, ticket, job):
        self.resources.consume(job.claims, 1)
        job.admitted = True
        self.record.wait(self.now_ns, job.request, job.label, job.since, (r for r, _ in job.claims))
        self.soon(Phase.LAUNCH, lambda: job.launch(ticket) if ticket in self._jobs else None)

    def _drain(self):
        self._drain_pending = False
        blocked = set()
        for ticket, job in tuple(self._waiting.items()):
            names = {r for r, _ in job.claims}
            if blocked.isdisjoint(names) and self.resources.available(job.claims):
                del self._waiting[ticket]
                self.resources.queue(job.claims, -1)
                self._grant(ticket, job)
            else:
                blocked.update(names)

    def release_slots(self, ticket):
        job = self._jobs.pop(ticket, None)
        if job is None:
            return False
        if job.admitted:
            self.resources.consume(job.claims, -1)
        elif self._waiting.pop(ticket, None) is not None:
            self.resources.queue(job.claims, -1)
        if self._waiting and job.claims and not self._drain_pending:
            self._drain_pending = True
            self.soon(Phase.ADMISSION, self._drain)
        return True

    def cpu_task(self, pool, duration_ns, *, cores=1, kind="cpu", request=None,
                 on_complete=None, rejected=None, on_start=None):
        if type(duration_ns) is not int or duration_ns < 0:
            raise ValueError("CPU demand must be nonnegative integer ns")
        duration_ns = max(1, duration_ns)  # A CPU slot is a real resource.
        def launch(ticket):
            self.record.emit(self.now_ns, "cpu_start", task=ticket, kind=kind, request=request)
            end = self.now_ns + duration_ns
            if on_start is not None:
                on_start(end)
            def finished():
                self.release_slots(ticket)
                charge = duration_ns * cores
                self.record.cpu_ns_by_kind[kind] += charge
                self.record.emit(self.now_ns, "cpu_complete", task=ticket, kind=kind,
                                 cpu_ns=charge, request=request)
                if on_complete is not None:
                    on_complete(self.now_ns)
            self.schedule(end, Phase.COMPLETE_RELEASE, finished)
        return self.request_slots(((pool, cores),), launch, label=kind,
                                  request=request, rejected=rejected)

    def call_policy(self, pool, decide, *, cost_ns=None, request=None, on_complete=None):
        cost_ns = self.default_strategy_cost_ns if cost_ns is None else cost_ns
        if type(cost_ns) is not int or cost_ns < 1:
            raise ValueError("policy work must use a positive virtual CPU charge")
        def ready(_):
            def decision():
                result = decide()
                if on_complete:
                    on_complete(self.now_ns, result)
            self.soon(Phase.DECISION, decision)
        return self.cpu_task(pool, cost_ns, kind="policy", request=request, on_complete=ready)

    def device_op(self, name, *, claims=(), compute_ns=0, memory_bytes=0, demand=(), request=None,
                  on_complete=None, ready_copies=()):
        from .invariants import assert_ready
        if (type(compute_ns) is not int or type(memory_bytes) is not int
                or min(compute_ns, memory_bytes) < 0):
            raise ValueError("invalid device compute or memory work")
        if not memory_bytes:
            if not compute_ns and not claims:
                return None  # Resource-free no-op; it does not schedule past phases.
            compute_ns = max(1, compute_ns)
        entries = demand_tuple(demand) if memory_bytes else ()
        if any(name not in self.resources.bandwidth for name, _ in entries):
            raise ValueError("unknown operator bandwidth resources")
        ready_copies = tuple(ready_copies)
        def launch(ticket):
            try:
                assert_ready(self, ready_copies)
            except (AssertionError, KeyError):
                self.release_slots(ticket)
                raise
            remaining = int(bool(compute_ns)) + int(bool(memory_bytes))
            self.record.emit(self.now_ns, "op_start", op=name, request=request)
            def finish():
                nonlocal remaining
                remaining -= 1
                if remaining == 0:
                    self.release_slots(ticket)
                    self.record.emit(self.now_ns, "op_complete", op=name, request=request)
                    if on_complete is not None:
                        on_complete(self.now_ns)
            if compute_ns:
                self.schedule(self.now_ns + compute_ns, Phase.COMPLETE_RELEASE, finish)
            if memory_bytes:
                self.stream.start(f"op:{ticket}", memory_bytes, entries,
                                  kind="operator", complete=lambda *_: finish())
        return self.request_slots(claims, launch, label=name, request=request)

    def view(self, tier, **scopes):
        from .views_gen import project
        return project(self, tier, **scopes)

    def CopyAsync(self, plan):
        return self.transfers.submit(plan)

    def OnComplete(self, h, cb):
        self.transfers.subscribe(h, cb, success_only=True)

    def FenceState(self, h):
        state = self.transfers.copies[h]
        return Pending() if state.completed_ns is None else Completed(state.completed_ns)

    def Publish(self, handle):
        self.transfers.publish(handle)

    def copy_status(self, h):
        return self.transfers.copies[h].status

    def when_copy_terminal(self, h, callback):
        self.transfers.subscribe(h, callback, success_only=False)

    def cancel_copy(self, h, trigger, *, at_ns=None):
        return self.transfers.cancel(h, trigger, at_ns=at_ns)

    def protect_copy_buffers(self, h, allocations):
        self.transfers.protect(h, allocations)

    def bind_copy_dependencies(self, h, predecessors):
        self.transfers.bind(h, predecessors)

    def Alloc(self, kind, bytes, align):
        handle = self.resources.reserve(kind, bytes, align)
        self.record.emit(self.now_ns, "alloc", handle=handle, pool=kind, bytes=bytes, align=align)
        return AllocationHandle(handle)

    def Free(self, handle):
        self.resources.free(handle)
        self.record.emit(self.now_ns, "free", handle=handle)

    def Reclaim(self, plan):
        if not isinstance(plan, ReclaimPlan):
            raise TypeError("expected a ReclaimPlan")
        # C1: payload and dependency-closure authority are jointly defined in P4.
        raise NotImplementedError("P4 must author and authorize the reclaim closure")
