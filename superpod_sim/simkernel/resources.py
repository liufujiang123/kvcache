"""Separate ledgers for capacity, slot admission and bandwidth."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Bandwidth:
    capacity_Bps: int
    kind: str
    direction: str
    plane: str | None


@dataclass(slots=True)
class Allocation:
    pool: str
    offset: int
    size: int
    pins: int = 0


@dataclass(slots=True)
class MemoryPool:
    capacity: int
    reserved: int
    allocations: dict = field(default_factory=dict)

    def holes(self):
        end = self.reserved
        for block in sorted(self.allocations.values(), key=lambda value: value.offset):
            yield end, block.offset
            end = block.offset + block.size
        yield end, self.capacity

    @property
    def used(self):
        return self.reserved + sum(a.size for a in self.allocations.values())


@dataclass(slots=True)
class Slots:
    count: int
    queue_depth: int | None
    used: int = 0
    queued: int = 0


class ResourceLedger:
    def __init__(self):
        self.bandwidth, self.memory, self.slots = {}, {}, {}
        self.kinds, self.allocations = {}, {}
        self._next_alloc = 0

    def add_bandwidth(self, name, rate, kind, direction, plane):
        if not name or name in self.bandwidth or type(rate) is not int or rate <= 0:
            raise ValueError("bandwidth requires a unique ID and positive integer B/s")
        self.bandwidth[name] = Bandwidth(rate, kind, direction, plane)

    def add_memory(self, name, capacity, reserved, kind):
        if (not name or name in self.memory or (kind is not None and kind in self.kinds)
                or type(capacity) is not int or type(reserved) is not int or not 0 <= reserved <= capacity):
            raise ValueError("invalid/duplicate memory pool or allocation kind")
        self.memory[name] = MemoryPool(capacity, reserved)
        if kind is not None:
            self.kinds[kind] = name

    def add_slots(self, name, count, depth):
        if (not name or name in self.slots or type(count) is not int or count < 1
                or (depth is not None and (type(depth) is not int or depth < 0))):
            raise ValueError("invalid/duplicate slot pool")
        self.slots[name] = Slots(count, depth)

    def reserve(self, kind, size, align):
        if type(size) is not int or type(align) is not int or min(size, align) < 1:
            raise ValueError("size and alignment must use positive integer bytes")
        name = self.kinds.get(kind, kind)
        pool = self.memory[name]
        for lo, hi in pool.holes():
            offset = -(-lo // align) * align
            if offset + size <= hi:
                handle = f"mem:{self._next_alloc}"
                self._next_alloc += 1
                pool.allocations[handle] = self.allocations[handle] = Allocation(name, offset, size)
                return handle
        raise MemoryError(f"insufficient aligned bytes in {name}")

    def free(self, handle):
        block = self.allocations[handle]
        if block.pins:
            raise ValueError("cannot release a pinned allocation")
        del self.memory[block.pool].allocations[handle]
        del self.allocations[handle]

    def normalize_claims(self, claims):
        totals = {}
        for name, units in claims:
            if name not in self.slots or type(units) is not int or units < 1:
                raise ValueError(f"invalid slot claim on {name}")
            totals[name] = totals.get(name, 0) + units
        if any(units > self.slots[name].count for name, units in totals.items()):
            raise ValueError("operation needs more slots than the pool has")
        return tuple(sorted(totals.items()))

    def available(self, claims):
        return all(self.slots[n].used + units <= self.slots[n].count for n, units in claims)

    def queue(self, claims, add):
        if add > 0 and any(self.slots[n].queue_depth is not None
                           and self.slots[n].queued >= self.slots[n].queue_depth
                           for n, _ in claims):
            raise BufferError("slot queue is full")
        for name, _ in claims:
            self.slots[name].queued += add

    def consume(self, claims, sign):
        for name, units in claims:
            pool = self.slots[name]
            pool.used += sign * units
            assert 0 <= pool.used <= pool.count, "slot oversubscription or double release"

    def validate(self):
        for pool in self.memory.values():
            assert all(0 <= lo <= hi <= pool.capacity for lo, hi in pool.holes())
            assert all(b.pins >= 0 for b in pool.allocations.values())
        for pool in self.slots.values():
            assert 0 <= pool.used <= pool.count and pool.queued >= 0
            assert pool.queue_depth is None or pool.queued <= pool.queue_depth
