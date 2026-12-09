"""CPU metadata model of an elastic, byte-budgeted state allocator."""

from dataclasses import dataclass
from math import lcm
from typing import Mapping


@dataclass(frozen=True)
class PagePlan:
    page_bytes: int
    shared_lcm: bool


def plan_pages(units: Mapping[str, int], alignment: int, lcm_limit: int) -> PagePlan:
    """Use a common page only as long as its size stays within the bound."""
    if (not units or type(alignment) is not int or type(lcm_limit) is not int
            or alignment <= 0 or lcm_limit < alignment):
        raise ValueError("need state types and 0 < alignment <= lcm_limit")
    if any(type(size) is not int or size <= 0 for size in units.values()):
        raise ValueError("state sizes must be positive")
    page = alignment
    for size in units.values():
        page = lcm(page, (size + alignment - 1) // alignment * alignment)
        if page > lcm_limit:
            return PagePlan(alignment, False)
    return PagePlan(page, True)


@dataclass(frozen=True)
class Allocation:
    id: int
    kind: str
    offset: int
    payload_bytes: int
    slot_bytes: int


class ElasticAllocator:
    """Homogeneous LCM pages or contiguous alignment-granularity extents.

    Addresses are modeled byte offsets, not driver mappings. An occupied page
    never moves; it can be reassigned to a different kind when entirely empty.
    Caller must hold pins during any simulated in-flight access.
    """

    def __init__(self, capacity: int, units: Mapping[str, int], *, alignment: int = 4096,
                 lcm_limit: int = 2 * 1024 * 1024):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be positive")
        self._units = dict(units)
        self.plan = plan_pages(self._units, alignment, lcm_limit)
        self._alignment = alignment
        self.capacity = capacity
        self._free = [(0, capacity // self.plan.page_bytes * self.plan.page_bytes)]
        self._pages: dict[int, tuple[str, set[int]]] = {}
        self._live: dict[int, Allocation] = {}
        self._pins: dict[int, int] = {}
        self._pending: set[int] = set()
        self._next_id = 0

    def _take(self, length: int) -> int:
        for i, (offset, available) in enumerate(self._free):
            if available >= length:
                if available == length:
                    self._free.pop(i)
                else:
                    self._free[i] = offset + length, available - length
                return offset
        raise MemoryError(f"no contiguous free extent of {length} bytes")

    def _release(self, offset: int, length: int) -> None:
        merged: list[tuple[int, int]] = []
        for start, size in sorted(self._free + [(offset, length)]):
            if merged and sum(merged[-1]) == start:
                prev, prev_size = merged.pop()
                merged.append((prev, prev_size + size))
            else:
                merged.append((start, size))
        self._free = merged

    def allocate(self, kind: str) -> Allocation:
        size = self._units[kind]
        page = self.plan.page_bytes
        if self.plan.shared_lcm:
            for base, (owner, free_slots) in self._pages.items():
                if owner == kind and free_slots:
                    break
            else:
                base = self._take(page)
                aligned = (size + self._alignment - 1) // self._alignment * self._alignment
                free_slots = set(range(page // aligned))
                self._pages[base] = kind, free_slots
            slot = min(free_slots)
            free_slots.remove(slot)
            slot_bytes = (size + self._alignment - 1) // self._alignment * self._alignment
            offset = base + slot * slot_bytes
        else:
            slot_bytes = (size + page - 1) // page * page
            offset = self._take(slot_bytes)
        self._next_id += 1
        result = Allocation(self._next_id, kind, offset, size, slot_bytes)
        self._live[result.id] = result
        return result

    def pin(self, allocation_id: int) -> None:
        if allocation_id not in self._live or allocation_id in self._pending:
            raise KeyError(allocation_id)
        self._pins[allocation_id] = self._pins.get(allocation_id, 0) + 1

    def unpin(self, allocation_id: int) -> None:
        pins = self._pins[allocation_id]
        if pins > 1:
            self._pins[allocation_id] = pins - 1
        else:
            del self._pins[allocation_id]
            if allocation_id in self._pending:
                self._pending.remove(allocation_id)
                self.free(allocation_id)

    def free(self, allocation_id: int) -> None:
        allocation = self._live[allocation_id]
        if allocation_id in self._pending:
            raise KeyError(allocation_id)
        if self._pins.get(allocation_id):
            self._pending.add(allocation_id)
            return
        del self._live[allocation_id]
        page = self.plan.page_bytes
        if self.plan.shared_lcm:
            base = allocation.offset // page * page
            _, slots = self._pages[base]
            slots.add((allocation.offset - base) // allocation.slot_bytes)
            if len(slots) == page // allocation.slot_bytes:
                del self._pages[base]
                self._release(base, page)
        else:
            self._release(allocation.offset, allocation.slot_bytes)

    def stats(self) -> dict[str, int]:
        """Distinguish stranded/rounding bytes from reusable free extents."""
        free = sum(size for _, size in self._free)
        payload = sum(a.payload_bytes for a in self._live.values())
        return {
            "payload_bytes": payload,
            "free_extent_bytes": free,
            "largest_free_extent_bytes": max((size for _, size in self._free), default=0),
            "unassigned_tail_bytes": self.capacity % self.plan.page_bytes,
            "page_slack_bytes": self.capacity - self.capacity % self.plan.page_bytes - free - payload,
            "pending_bytes": sum(self._live[i].payload_bytes for i in self._pending),
        }
