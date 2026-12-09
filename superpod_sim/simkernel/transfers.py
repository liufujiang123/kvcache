"""Authorized single-copy entry point and descriptor/staging/fence lifetimes."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..frozen.engine_api import CopyHandle, CopyMode, CopyPlan, Phase
from .stream_model import demand_tuple


@dataclass(frozen=True, slots=True)
class Leg:
    demand: tuple[tuple[str, int], ...]
    slots: tuple[tuple[str, int], ...] = ()
    startup_ns: int = 0


@dataclass(frozen=True, slots=True)
class Route:
    token: str
    src: str
    dst: str
    mode: CopyMode
    legs: tuple[Leg, ...]
    staging_pool: str | None = None
    submit_pool: str | None = None
    submit_ns: int = 0
    complete_pool: str | None = None
    complete_ns: int = 0


@dataclass(slots=True)
class Copy:
    plan: CopyPlan
    route: Route
    serial: int
    status: str = "pending"
    terminal_ns: int | None = None
    completed_ns: int | None = None
    receipt_due: int | None = None
    published: bool = False
    begun: bool = False
    descriptor: int | None = None
    active_flow: str | None = None
    scratch: str | None = None
    protected: tuple = ()
    dependencies: tuple = ()
    successful: list = field(default_factory=list)
    terminal: list = field(default_factory=list)


class Transfers:
    def __init__(self, sim):
        self.sim, self.resources, self.stream = sim, sim.resources, sim.stream
        self.routes, self.copies = {}, {}

    def register(self, route):
        if not isinstance(route, Route) or not route.token or route.token in self.routes:
            raise ValueError("missing/duplicate route token")
        if not isinstance(route.mode, CopyMode):
            raise ValueError("invalid access mode")
        is_staged = route.mode is CopyMode.STAGED
        if len(route.legs) != (2 if is_staged else 1):
            raise ValueError("staged needs exactly two legs; direct needs one")
        if ((is_staged and route.staging_pool not in self.resources.memory)
                or (not is_staged and route.staging_pool is not None)):
            raise ValueError("only staged copies require a known staging memory pool")
        legs = []
        for leg in route.legs:
            demand = demand_tuple(leg.demand)
            if (any(res not in self.resources.bandwidth for res, _ in demand)
                    or type(leg.startup_ns) is not int or leg.startup_ns < 0):
                raise ValueError("route leg has unknown resources or invalid startup")
            legs.append(Leg(demand, self.resources.normalize_claims(leg.slots), leg.startup_ns))
        for pool, ns in ((route.submit_pool, route.submit_ns), (route.complete_pool, route.complete_ns)):
            if (type(ns) is not int or ns < 0 or (ns and pool is None)
                    or (pool is not None and pool not in self.resources.slots)):
                raise ValueError("CPU latency requires a valid finite slot pool")
        self.routes[route.token] = replace(route, legs=tuple(legs))

    def submit(self, plan):
        if not isinstance(plan, CopyPlan):
            raise TypeError("CopyPlan is required")
        if (type(plan.bytes) is not int or type(plan.priority) is not int
                or plan.bytes < 1 or plan.priority < 0 or not isinstance(plan.cancel_on, tuple)):
            raise ValueError("invalid copy byte count, priority, or cancellation tags")
        route = self.routes.get(plan.route_token)
        if route is None or (route.src, route.dst, route.mode) != (plan.src, plan.dst, plan.mode):
            raise ValueError("fabric token does not authorize these endpoints or mode")
        if any(res in self.stream.disabled for leg in route.legs for res, _ in leg.demand):
            raise ValueError("route currently unavailable")
        serial = len(self.copies)
        handle = CopyHandle(f"copy:{serial}")
        self.copies[handle] = Copy(plan, route, serial)
        self.sim.record.emit(self.sim.now_ns, "copy_submit", copy=handle, bytes=plan.bytes,
                             token=route.token, mode=plan.mode.value)
        self.sim.soon(Phase.ADMISSION, lambda: self._gate_dependencies(handle))
        return handle

    def bind(self, h, predecessors):
        c = self.copies[h]
        if c.begun or c.terminal_ns is not None:
            raise ValueError("dependencies must be bound before admission")
        pred = tuple(dict.fromkeys(predecessors))
        if any(self.copies[p].serial >= c.serial for p in pred):
            raise ValueError("copy dependency must be an already submitted predecessor")
        c.dependencies = pred

    def _gate_dependencies(self, h):
        c = self.copies[h]
        if c.terminal_ns is not None:
            return
        c.begun = True
        pred = [self.copies[p] for p in c.dependencies]
        if any(p.status in {"failed", "cancelled"} for p in pred):
            self._finish(h, "failed", ValueError("dependency did not complete"))
        elif any(p.terminal_ns is None for p in pred):
            waiting = next(p for p in c.dependencies if self.copies[p].terminal_ns is None)
            self.subscribe(waiting, lambda *_: self._gate_dependencies(h), success_only=False)
        elif c.route.submit_pool is None:
            self._queue_leg(h, 0)
        else:
            self.sim.cpu_task(c.route.submit_pool, c.route.submit_ns, kind="copy_submit",
                request=h, on_complete=lambda _: self._queue_leg(h, 0),
                rejected=lambda err: self._finish(h, "failed", err))

    def _queue_leg(self, h, i):
        c = self.copies[h]
        if c.terminal_ns is not None:
            return
        leg = c.route.legs[i]
        if c.route.staging_pool is not None and c.scratch is None:
            try:
                c.scratch = self.sim.Alloc(c.route.staging_pool, c.plan.bytes, 1)
            except MemoryError as error:
                self._finish(h, "failed", error)
                return
        def start(_ticket):
            if c.terminal_ns is not None:
                return
            c.status = "running"
            def launch():
                c.active_flow = f"{h}/leg:{i}"
                self.stream.start(c.active_flow, c.plan.bytes, leg.demand, weight=c.plan.priority + 1,
                                  kind=c.plan.mode.value, complete=finished)
            if leg.startup_ns:
                self.sim.schedule(self.sim.now_ns + leg.startup_ns, Phase.LAUNCH, launch,
                                  live=lambda: c.terminal_ns is None)
            else:
                launch()
        def finished(_, _tick):
            c.active_flow = None
            self.sim.release_slots(c.descriptor)
            c.descriptor = None
            if i + 1 < len(c.route.legs):
                self.sim.soon(Phase.ADMISSION, lambda: self._queue_leg(h, i + 1))
            elif c.route.complete_pool is None:
                self._finish(h, "completed")
            else:
                self.sim.cpu_task(c.route.complete_pool, c.route.complete_ns, kind="copy_complete",
                    request=h, on_start=lambda tick: setattr(c, "receipt_due", tick),
                    on_complete=lambda _: self._finish(h, "completed"),
                    rejected=lambda err: self._finish(h, "failed", err))
        c.descriptor = self.sim.request_slots(leg.slots, start, label=f"copy_leg:{i}", request=h,
                                              rejected=lambda err: self._finish(h, "failed", err))

    def _finish(self, h, status, error=None):
        c = self.copies[h]
        if c.terminal_ns is not None:
            return
        now = self.sim.now_ns
        c.status, c.terminal_ns = status, now
        self.sim.release_slots(c.descriptor)
        c.descriptor = None
        if c.scratch is not None:
            self.sim.Free(c.scratch)
            c.scratch = None
        for handle in c.protected:
            self.resources.allocations[handle].pins -= 1
        c.protected = ()
        if status == "completed":
            c.completed_ns = now
        self.sim.record.emit(now, "copy_" + status, copy=h, error=None if error is None else str(error))
        if status == "completed":
            self.sim.record.emit(now, "fence", copy=h)
        successful, terminal = tuple(c.successful), tuple(c.terminal)
        c.successful.clear()
        c.terminal.clear()
        if status == "completed":
            for cb in successful:
                cb(now)
        for cb in terminal:
            cb(status, now)

    def subscribe(self, h, callback, *, success_only):
        c = self.copies[h]
        if c.terminal_ns is None:
            (c.successful if success_only else c.terminal).append(callback)
        elif success_only and c.completed_ns is not None:
            callback(c.completed_ns)
        elif not success_only:
            callback(c.status, c.terminal_ns)

    def protect(self, h, handles):
        c = self.copies[h]
        if c.begun or c.terminal_ns is not None:
            raise ValueError("copy buffers must be bound before admission")
        additions = tuple(handle for handle in dict.fromkeys(handles) if handle not in c.protected)
        blocks = [self.resources.allocations[handle] for handle in additions]
        for block in blocks:
            block.pins += 1
        c.protected += additions

    def cancel(self, h, trigger, *, at_ns=None):
        """Request cancellation; no success implied by an accepted request.

        Settle service already consumed at the cancellation tick. Actual final
        completion wins a tie. An intermediate staged leg is not a fence.
        CPU work issued beforehand is not preempted or refunded; descriptor
        and scratch ownership are released at effective cancellation.
        """
        c = self.copies[h]
        if c.terminal_ns is not None or trigger not in c.plan.cancel_on:
            return False
        def apply():
            if c.terminal_ns is not None or self.sim.now_ns == c.receipt_due:
                return
            if c.active_flow is not None:
                self.stream.cancel(c.active_flow)
                c.active_flow = None
            if c.terminal_ns is None:
                self._finish(h, "cancelled")
        if at_ns is None:
            self.sim.soon(Phase.COMPLETE_RELEASE, apply)
        else:
            self.sim.schedule(at_ns, Phase.COMPLETE_RELEASE, apply)
        return True  # Request accepted, not a prediction of which side wins.

    def publish(self, h):
        c = self.copies[h]
        if c.completed_ns is None or c.published:
            raise AssertionError("Publish requires a successful completion and no prior publish")
        c.published = True
        self.sim.record.emit(self.sim.now_ns, "publish", copy=h, fence_ns=c.completed_ns)
