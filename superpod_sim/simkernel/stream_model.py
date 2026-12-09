"""Exact rational weighted max-min flow model; only affected components solve."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

from ..frozen.engine_api import Phase


NANO = 10**9


def demand_tuple(demand):
    values = defaultdict(int)
    for resource, coefficient in demand:
        if not resource or type(coefficient) is not int or coefficient < 1:
            raise ValueError("work/payload coefficients must be positive integers")
        values[resource] += coefficient
    if not values:
        raise ValueError("a nonempty bandwidth path is required")
    return tuple(sorted(values.items()))


def _ratio(numerator, denominator):
    # Preserve integer fast paths without introducing binary floating point.
    if type(numerator) is int and type(denominator) is int:
        quotient, rest = divmod(numerator, denominator)
        return Fraction(numerator, denominator) if rest else quotient
    result = Fraction(numerator) / denominator
    return result.numerator if result.denominator == 1 else result


def _progressive_fill(capacities, demand, weights, order):
    remaining = capacities.copy()
    active = list(order)
    rates = dict.fromkeys(active, 0)
    while active:
        slope = defaultdict(int)
        for f in active:
            w = weights[f]
            for r, a in demand[f]:
                slope[r] += a * w
        limiting = {r: _ratio(remaining[r], total) for r, total in slope.items()}
        step = min(limiting.values())
        saturated = {r for r, amount in limiting.items() if amount == step}
        continuing = []
        for f in active:
            rates[f] += step * weights[f]
            if saturated.isdisjoint(r for r, _ in demand[f]):
                continuing.append(f)
        if continuing:
            for r, weight_total in slope.items():
                remaining[r] -= weight_total * step
        active = continuing
    return rates


def weighted_max_min(capacities, demands, weights):
    """Lexicographic progressive filling over the nondecreasing x_f/w_f."""
    rates = {r: Fraction(c) for r, c in capacities.items()}
    demand = {f: demand_tuple(d) for f, d in demands.items()}
    if (weights.keys() != demand.keys() or any(w <= 0 for w in weights.values())
            or any(c < 0 for c in rates.values())
            or any(r not in rates for d in demand.values() for r, _ in d)):
        raise ValueError("invalid capacities, weights or demand")
    return _progressive_fill(rates, demand, weights, sorted(demand))


@dataclass(slots=True)
class Flow:
    demand: tuple
    bytes: int
    weight: int
    updated: int
    done: object
    kind: str
    remaining: int | Fraction
    rate: int | Fraction = 0
    generation: int = 0
    finish: int | None = None
    sharing: frozenset = frozenset()

    def remaining_at(self, tick):
        return max(0, self.remaining - self.rate * (tick - self.updated))


class StreamModel:
    def __init__(self, sim, batch_launches):
        self.sim = sim
        self.resources, self.record = sim.resources.bandwidth, sim.record
        self.active, self.terminal = {}, {}
        self.index = defaultdict(set)
        self.disabled, self.pending = set(), set()
        self.ledger = defaultdict(int)
        self.recalculations = 0
        self.stale_events = 0
        self.batch_launches = batch_launches

    def _component(self, resources):
        queue = list(resources)
        seen, flows = set(), set()
        while queue:
            r = queue.pop()
            if r in seen:
                continue
            seen.add(r)
            for fid in self.index.get(r, ()):
                if fid not in flows:
                    flows.add(fid)
                    queue.extend(n for n, _ in self.active[fid].demand if n not in seen)
        return flows

    def _advance(self, ids):
        now = self.sim.now_ns
        for fid in sorted(ids):
            current = self.active[fid]
            if current.updated == now:
                continue
            left = current.remaining_at(now)
            delta = current.remaining - left
            assert 0 <= delta <= current.remaining
            if delta:
                for res, coefficient in current.demand:
                    amount = coefficient * delta
                    self.ledger[res] += amount
                    self.record.service(now, fid, res, amount, current.kind, self.resources[res],
                                        current.updated, res in current.sharing)
            current.updated, current.remaining = now, left

    def _close(self, fid, status):
        f = self.active.pop(fid)
        for res, _ in f.demand:
            self.index[res].remove(fid)
        total = f.bytes - f.remaining
        self.terminal[fid] = (status, total)
        self.record.emit(self.sim.now_ns, "flow_" + status, flow=fid, bytes=total, remaining=f.remaining)
        return f

    def _settle(self, affected):
        return [(fid, self._close(fid, "completed")) for fid in sorted(affected)
                if self.active[fid].remaining == 0]

    def _notify(self, completed):
        for fid, f in completed:
            if f.done is not None:
                f.done(fid, self.sim.now_ns)

    def _refill(self, affected):
        pending = affected.intersection(self.active)
        while pending:
            first = min(pending)
            component = sorted(self._component(r for r, _ in self.active[first].demand))
            pending.difference_update(component)
            demands = {fid: self.active[fid].demand for fid in component}
            resources = {r for path in demands.values() for r, _ in path}
            # Solve in integer bytes/s; divide once per completed rate vector.
            cap = {r: self.resources[r].capacity_Bps if r not in self.disabled else 0 for r in resources}
            rates = _progressive_fill(cap, demands, {fid: self.active[fid].weight for fid in component},
                                      component)
            self.recalculations += 1
            used, contenders = defaultdict(int), defaultdict(int)
            for fid, demand in demands.items():
                for r, coefficient in demand:
                    used[r] += coefficient * rates[fid]
                    contenders[r] += int(rates[fid] > 0)
            assert all(used[r] <= cap[r] for r in cap), "bandwidth oversubscription"
            for fid in component:
                flow = self.active[fid]
                rate = _ratio(rates[fid], NANO)
                end = self.sim.now_ns + ceil(_ratio(flow.remaining, rate)) if rate else None
                if end != flow.finish:
                    flow.finish, flow.generation = end, flow.generation + 1
                    generation = flow.generation
                    if end is not None:
                        self.sim.schedule(end, Phase.COMPLETE_RELEASE,
                            lambda fid=fid: self._complete(fid),
                            live=lambda fid=fid, g=generation: self._live(fid, g))
                flow.rate = rate
                flow.sharing = frozenset(r for r, a in flow.demand if contenders[r] > 1
                                         and used[r] == cap[r] and a * rates[fid] < cap[r])

    def _live(self, fid, generation):
        f = self.active.get(fid)
        if f is None or f.generation != generation:
            self.stale_events += 1
            return False
        return True

    def _complete(self, fid):
        impacted = self._component(r for r, _ in self.active[fid].demand)
        self._advance(impacted)
        assert not self.active[fid].remaining, "completion before service"
        finished = self._settle(impacted)
        self._refill(impacted)
        self._notify(finished)

    def start(self, fid, nbytes, demand, *, weight=1, kind, complete=None):
        if (fid in self.active or fid in self.terminal or type(nbytes) is not int
                or type(weight) is not int or min(nbytes, weight) < 1):
            raise ValueError("flow IDs are single-use and sizes/weights positive integers")
        path = demand_tuple(demand)
        if any(res not in self.resources for res, _ in path):
            raise ValueError("unknown bandwidth resource")
        now = self.sim.now_ns
        self.active[fid] = Flow(path, nbytes, weight, now, complete, kind, nbytes)
        for res, _ in path:
            self.index[res].add(fid)
            self.pending.add(res)
        self.record.emit(now, "flow_start", flow=fid, bytes=nbytes, demand=path, kind=kind)
        if not self.batch_launches:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        impacted = self._component(self.pending)
        self.pending.clear()
        self._advance(impacted)
        finished = self._settle(impacted)
        self._refill(impacted)
        self._notify(finished)

    def cancel(self, fid):
        self.flush()
        f = self.active.get(fid)
        if f is None:
            return False
        impacted = self._component(r for r, _ in f.demand)
        self._advance(impacted)
        finished = self._settle(impacted)  # Actual completion wins same-tick cancellation.
        cancelled = fid in self.active
        if cancelled:
            self._close(fid, "cancelled")
        self._refill(impacted)
        self._notify(finished)
        return cancelled

    def set_available(self, resource, available):
        self.flush()
        if resource not in self.resources:
            raise KeyError(resource)
        if available == (resource not in self.disabled):
            return
        impacted = self._component([resource])
        self._advance(impacted)
        finished = self._settle(impacted)
        (self.disabled.discard if available else self.disabled.add)(resource)
        self.record.emit(self.sim.now_ns, "bandwidth_availability", resource=resource,
                         available=available)
        self._refill(impacted)
        self._notify(finished)

    def measure(self):
        self.flush()
        self._advance(self.active)
        assert all(f.remaining for f in self.active.values())
