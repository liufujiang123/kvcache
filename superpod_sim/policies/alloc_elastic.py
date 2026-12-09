"""Allocation proposals and their separate, trusted reference layout.

Policies receive only the scoped frozen projection. AllocationArena models byte
offsets for the *executor*, not another policy input. Its reservations are not
P1 allocation handles. Remote offsets are not dereferenceable pointers: the
caller must actually reserve the reported pool and submit any required copy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import lcm
from typing import Mapping

from ..frozen.engine_api import AllocationDemand
from ..frozen.views import L0Bare, L1State
from .contracts import Grant, ReclaimPlan, Wait, WaitReason


def _positive(n):
    return type(n) is int and n > 0


def _up(n, a):
    return (n + a - 1) // a * a


def _shares(capacity, weights, alignment):
    """Largest remainder, stable kind tiebreak; no imaginary rounding bytes."""
    chunks = capacity // alignment
    total = sum(weights.values())
    shares = {k: chunks*w//total for k, w in weights.items()}
    order = sorted(weights, key=lambda k: (-(chunks*weights[k] % total), k))
    for k in order[:chunks-sum(shares.values())]:
        shares[k] += 1
    return {k: v*alignment for k, v in shares.items()}


class BaselineAllocation:
    tier = "L0_bare"
    mode = ""
    reclaim_on_pressure = False

    def __init__(self, page_bytes=1):
        if not _positive(page_bytes):
            raise ValueError("positive view-page size in bytes required")
        self.page_bytes = page_bytes

    def allocate(self, demand: AllocationDemand, views: L0Bare):
        free = views.free_pages.value * self.page_bytes
        if demand.bytes <= free:
            return Grant()
        if self.reclaim_on_pressure and views.occupied_bytes.value > 0:
            return ReclaimPlan(demand.bytes-free)
        return Wait(WaitReason.CAPACITY)


class ElasticAllocation(BaselineAllocation):
    tier = "L1_state"
    mode = "elastic"

    def allocate(self, demand: AllocationDemand, views: L1State):
        free = views.free_pages.value * self.page_bytes
        if demand.bytes <= free:
            return Grant()
        # Legal kinds only from this L1 state summary; never a victim ID.
        candidates = [(s.occupied_bytes, s.state_kind) for s in views.state_occupancy.value
                      if s.occupied_bytes > 0 and s.state_kind != demand.kind]
        if candidates:
            return ReclaimPlan(demand.bytes-free, max(candidates)[1])
        if views.occupied_bytes.value > 0:
            return ReclaimPlan(demand.bytes-free)
        return Wait(WaitReason.CAPACITY)


def make_allocator(mode, page_bytes=1):
    from .base_static import StaticAllocation
    from .base_dynamic import DynamicAllocation
    from .base_lru import LRUAllocation
    from .base_scaleup import ScaleupAllocation
    return {"static": StaticAllocation, "dynamic": DynamicAllocation,
            "lru": LRUAllocation, "scaleup": ScaleupAllocation,
            "elastic": ElasticAllocation}[mode](page_bytes)


@dataclass(frozen=True, slots=True)
class ReservationResult:
    ok: bool
    reason: str
    domain: str | None = None
    offset: int | None = None
    evicted: tuple[str, ...] = ()
    borrowed_bytes: int = 0  # bytes in an external donor slot (does NOT copy them)
    borrowed_band_bytes: int = 0  # incremental physical chunk entitlement above slow quota


@dataclass(frozen=True, slots=True)
class _Block:
    key: str
    kind: str
    home: str
    domain: str
    offset: int
    size: int
    alignment: int
    slot: int
    # Entire owned physical chunk. Only homogeneous pages can share a chunk.
    base: int
    chunk: int
    paged: bool
    reclaimable: bool
    touched: int
    pins: int = 0
    flights: int = 0


@dataclass(frozen=True, slots=True)
class Fragmentation:
    """Target-unit bytes fitting immediately without eviction or compaction.

    All modes share the total physical denominator. Free = capacity - payload;
    inter-band includes inaccessible domains, sealed foreign-type pages and
    borrow caps. Intra-subpool includes alignment, tails and own internal slack.
    """
    capacity_bytes: int
    occupied_bytes: int
    free_bytes: int
    allocatable_bytes: int
    intra_unavailable_bytes: int
    inter_unavailable_bytes: int
    pinned_bytes: int
    inflight_bytes: int
    compacted_bytes: int

    @property
    def intra_fragmentation(self):
        return self.intra_unavailable_bytes/self.free_bytes if self.free_bytes else 0.0

    @property
    def inter_fragmentation(self):
        return self.inter_unavailable_bytes/self.free_bytes if self.free_bytes else 0.0


@dataclass(frozen=True, slots=True)
class CompactTicket:
    serial: int
    key: str
    domain: str
    src_offset: int
    dst_offset: int
    bytes: int


class AllocationArena:
    """Trusted sparse physical layout shared by every control.

    'static' uses fixed type bands in the home domain; 'scaleup' exposes donor
    domains with the same startup split. 'dynamic' shares idle pages locally.
    'lru' spans authorized domains and may reclaim cache objects in global
    last-touch order. 'elastic' bounds fast typed-band borrowing and remote
    slots; its slow epoch reapportions quota by already offered demand bytes.

    Each domain is one instance's authorized arena (or use instance-qualified
    names). All reservations retain the real domain/offset until explicit free
    or fenced compaction. Each P4 replay uses its own fresh arena.
    """
    MODES = frozenset(("static", "dynamic", "lru", "scaleup", "elastic"))

    def __init__(self, capacities: Mapping[str, int], units: Mapping[str, int], *,
                 alignment=1, lcm_limit=2**21, epoch=8,
                 borrow_limit_bytes=None, weights=None):
        if (not capacities or not units or not _positive(alignment)
                or not _positive(lcm_limit) or lcm_limit < alignment
                or not _positive(epoch)):
            raise ValueError("invalid pool/page/epoch configuration")
        self.capacities, self.units = dict(capacities), dict(units)
        for group in (self.capacities, self.units):
            if not all(type(k) is str and k and _positive(v) for k, v in group.items()):
                raise ValueError("invalid domain, kind, or size")
        weights = {k: 1 for k in units} if weights is None else dict(weights)
        if set(weights) != set(units) or not all(map(_positive, weights.values())):
            raise ValueError("one positive integer weight per configured kind")
        self.alignment, self.epoch = alignment, epoch
        page = alignment
        for size in units.values():
            page = lcm(page, _up(size, alignment))
            if page > lcm_limit:
                break
        self.uses_lcm = page <= lcm_limit
        self.page_bytes = page if self.uses_lcm else alignment
        self.borrow_limit = (max(self.page_bytes, sum(capacities.values())//8)
                             if borrow_limit_bytes is None else borrow_limit_bytes)
        if type(self.borrow_limit) is not int or self.borrow_limit < 0:
            raise ValueError("invalid fast borrow bound")
        self.fixed = {d: _shares(cap, weights, alignment) for d, cap in capacities.items()}
        self.quotas = {d:q.copy() for d,q in self.fixed.items()}
        self._offered = {d: {k: 0 for k in units} for d in capacities}
        self._rows: dict[str, _Block] = {}
        # Caller uses generation-qualified IDs: a late release cannot affect a
        # newly allocated incarnation even if the engine recycles its address.
        self._issued_keys: set[str] = set()
        self._pending: dict[int, tuple[CompactTicket, _Block]] = {}
        self._clock = self._serial = self._epoch_idx = self.compacted_bytes = 0
        self._mode = None
        self._time = 0
        self.failures: dict[str, int] = {}

    def _verify(self, mode, kind, domain):
        if mode not in self.MODES or kind not in self.units or domain not in self.capacities:
            raise ValueError("unknown allocation mode, kind, or domain")
        if self._mode is not None and self._mode != mode:
            raise ValueError("new mode requires fresh replay arena")

    def _domains(self, mode, domain):
        if mode in ("static", "dynamic"):
            return (domain,)
        return (domain, *sorted(d for d in self.capacities if d != domain))

    def _zones(self, mode, kind, d):
        if mode not in ("static", "scaleup"):
            return 0, self.capacities[d]
        bands = self.fixed[d]
        start = sum(bands[k] for k in bands if k < kind)
        return start, start+bands[kind]

    def _blocks(self, d):
        return [r for r in (*self._rows.values(), *(b for _, b in self._pending.values()))
                if r.domain == d]

    def _layout(self, mode, k, d):
        lo, hi = self._zones(mode, k, d)
        allrows = self._blocks(d)
        chunks = {}
        for b in allrows:
            chunks.setdefault((b.base, b.chunk), []).append(b)
        holes = []
        cursor = lo
        for base, length in sorted(chunks):
            if base+length <= lo or base >= hi:
                continue
            if cursor < base:
                holes.append((cursor,base))
            cursor = max(cursor,base+length)
        if cursor < hi:
            holes.append((cursor,hi))
        return chunks, holes

    def _external_room(self, mode, d, home):
        if mode != "elastic" or d == home:
            return self.capacities[d]
        # Bound all external slots in the donor, not each remote requester separately.
        # Subtract from the byte budget; only empty holes or like-type slots are eligible.
        return max(0, self.borrow_limit-sum(b.slot for b in self._blocks(d) if b.home != d))

    def _headroom(self, mode, k, d, chunks):
        if mode != "elastic":
            return self.capacities[d]
        charged = dict.fromkeys(self.units, 0)
        for (_,length), rows in chunks.items():
            charged[rows[0].kind] += length
        quota = self.quotas[d]
        debt = sum(max(0, used-quota[kind]) for kind, used in charged.items())
        return max(0, quota[k]-charged[k]) + max(0, self.borrow_limit-debt)

    def _advance(self, tick, d, k, n):
        if type(tick) is not int or tick < self._time:
            raise ValueError("monotone simulated tick required")
        self._time = tick
        idx = tick//self.epoch
        if idx != self._epoch_idx:
            for domain, offered in self._offered.items():
                if any(offered.values()):
                    prior = self.quotas[domain]
                    # Slow loop retains prior byte entitlement as a stabilizing term.
                    self.quotas[domain] = _shares(self.capacities[domain],
                        {kind: 1+prior[kind]+offered[kind] for kind in offered}, self.alignment)
                self._offered[domain] = dict.fromkeys(offered, 0)
            self._epoch_idx = idx
        self._offered[d][k] += n

    def _find(self, mode, key, k, n, home, align, reclaimable):
        for d in self._domains(mode, home):
            chunks, holes = self._layout(mode,k,d)
            a = lcm(self.alignment,align)
            slot = _up(self.units[k],self.alignment)
            paged = self.uses_lcm and n <= self.units[k] and slot % a == 0
            if not paged:
                slot = _up(n,self.alignment)
            if self._external_room(mode,d,home) < slot:
                continue
            block = lambda off,base,chunk: _Block(key,k,home,d,off,n,a,slot,base,chunk,paged,
                                                 reclaimable,self._clock)
            if paged:
                for (base,length), rows in sorted(chunks.items()):
                    if not rows[0].paged or rows[0].kind != k or base % a:
                        continue
                    occupied = {r.offset for r in rows}
                    off = base
                    while off in occupied:
                        off += slot
                    if off+slot <= base+length:
                        return block(off,base,length)
            length = self.page_bytes if paged and mode not in ('static','scaleup') else slot
            if self._headroom(mode,k,d,chunks) < length:
                continue
            for left,right in holes:
                off = _up(left,a)
                if off+length <= right:
                    return block(off,off,length)
        return None

    def reserve(self, mode, key, kind, nbytes, *, domain="local", align=1, tick=0,
                reclaimable=False, allow_reclaim=False, reclaim_kind=None):
        """All-or-none; only permit eviction in an authorized reclaim action.

        Mark a reservation reclaimable only for an immutable evictable cache
        entry. Existing objects remain unchanged on failure. First try a pure
        grant; eviction candidates are unpinned, non-in-flight and in scope.
        """
        self._verify(mode,kind,domain)
        if (type(key) is not str or not key or key in self._issued_keys or not _positive(nbytes)
                or not _positive(align) or (reclaim_kind is not None and reclaim_kind not in self.units)):
            raise ValueError("invalid duplicate key, size, kind, or alignment")
        self._mode = mode
        if mode == "elastic":
            self._advance(tick,domain,kind,nbytes)
        self._clock += 1
        def find():
            return self._find(mode,key,kind,nbytes,domain,align,reclaimable)
        row = find()
        eligible = sorted((b for b in self._rows.values() if b.reclaimable
                    and b.domain in self._domains(mode,domain)
                    and (reclaim_kind is None or b.kind == reclaim_kind)
                    and (mode not in ("static","scaleup") or b.kind == kind)),
                    key=lambda b: (b.touched,b.key))
        removed = []
        if row is None and allow_reclaim:
            for b in eligible:
                if b.pins or b.flights:
                    continue
                removed.append(self._rows.pop(b.key))
                row = find()
                if row is not None:
                    break
        if row is None:
            reason = "capacity_or_fragmentation"
            if allow_reclaim:
                # Attribute protection only if releasing that constraint could
                # actually satisfy this shape in an authorized physical zone.
                def could_fit(ignoring):
                    blocked = [b for b in eligible if b.key in self._rows and ignoring(b)]
                    if not blocked:
                        return False
                    for item in blocked:
                        del self._rows[item.key]
                    try:
                        return find() is not None
                    finally:
                        self._rows.update({item.key:item for item in blocked})
                if could_fit(lambda b: b.pins and not b.flights):
                    reason = "pinned"
                elif could_fit(lambda b: b.flights and not b.pins):
                    reason = "inflight"
                elif could_fit(lambda b: b.flights or b.pins):
                    reason = "pinned_and_inflight"
            self._rows.update({b.key:b for b in removed})
            self.failures[reason] = self.failures.get(reason,0)+1
            return ReservationResult(False,reason)
        band_credit = 0
        if mode == "elastic":
            chunks,_ = self._layout(mode,kind,row.domain)
            used = sum(length for (_,length),rows in chunks.items() if rows[0].kind == kind)
            quota = self.quotas[row.domain][kind]
            new = 0 if (row.base,row.chunk) in chunks else row.chunk
            band_credit = max(0,used+new-quota)-max(0,used-quota)
        self._rows[key] = row
        self._issued_keys.add(key)
        return ReservationResult(True,"ok",row.domain,row.offset,tuple(b.key for b in removed),
                                 row.slot if row.home != row.domain else 0,band_credit)

    def preview(self, *args, **kwargs):
        """Atomic dry-run used before the real backend accepts this reservation."""
        clone = AllocationArena(self.capacities, self.units, alignment=self.alignment,
            epoch=self.epoch, lcm_limit=(self.page_bytes if self.uses_lcm else self.alignment),
            borrow_limit_bytes=self.borrow_limit)
        clone.fixed = self.fixed
        clone.quotas = {d:q.copy() for d,q in self.quotas.items()}
        clone._offered = {d:v.copy() for d,v in self._offered.items()}
        clone._rows, clone._pending = self._rows.copy(), self._pending.copy()
        clone._issued_keys = self._issued_keys.copy()
        clone._clock, clone._serial, clone._epoch_idx = self._clock,self._serial,self._epoch_idx
        clone._time,clone._mode = self._time,self._mode
        return clone.reserve(*args, **kwargs)

    def touch(self, key):
        self._clock += 1
        self._rows[key] = replace(self._rows[key],touched=self._clock)

    def protect(self, key, *, pins=0, inflight=0):
        """Trusted deltas from actual lease/fence events, not an auto-free fence."""
        b = self._rows[key]
        if (type(pins) is not int or type(inflight) is not int or b.pins+pins < 0
            or b.flights+inflight < int(any(t.key == key for t,_ in self._pending.values()))
            or ((pins or inflight) and any(t.key == key for t,_ in self._pending.values()))):
            raise ValueError("invalid protection update or compaction in flight")
        self._rows[key] = replace(b,pins=b.pins+pins,flights=b.flights+inflight)

    def release(self, key):
        b = self._rows[key]
        if b.pins or b.flights:
            return False
        del self._rows[key]
        return True

    def begin_compact(self):
        """Reserve a same-domain destination in a fuller page; schedule no hidden copy."""
        for d in sorted(self.capacities):
            chunks = {}
            for b in self._blocks(d):
                if b.paged:
                    chunks.setdefault((b.kind,b.base),[]).append(b)
            for (k,src), srcrows in sorted(chunks.items(),key=lambda item:(len(item[1]),item[0])):
                candidates = sorted((b for b in srcrows if not b.pins and not b.flights
                                     and b.key in self._rows),key=lambda b:b.offset)
                if not candidates:
                    continue
                b = candidates[0]
                for (kind,dst), dstrows in sorted(chunks.items(),key=lambda i:(-len(i[1]),i[0])):
                    if kind != k or (len(dstrows),-dst) <= (len(srcrows),-src):
                        continue
                    occupied = {r.offset for r in dstrows}
                    off = dst
                    while off in occupied:
                        off += b.slot
                    if off % b.alignment or off+b.slot > dst+b.chunk:
                        continue
                    if self._external_room(self._mode,d,b.home) < b.slot:
                        continue
                    self._serial += 1
                    t = CompactTicket(self._serial,b.key,d,b.offset,off,b.size)
                    self._rows[b.key] = replace(b,flights=b.flights+1)
                    self._pending[t.serial] = t,replace(b,offset=off,base=dst,flights=1)
                    return t
        return None

    def finish_compact(self, ticket, *, completed):
        """Trusted callback after actual copy completion or confirmed cancellation.

        On abort, caller still accounts the bytes actually copied via P1.
        Neither compaction nor moving a page is instantaneous or free.
        """
        if type(completed) is not bool:
            raise TypeError("completion/abort disposition required")
        issued, dest = self._pending[ticket.serial]
        if issued != ticket:
            raise ValueError("not the outstanding move")
        del self._pending[ticket.serial]
        old = self._rows[ticket.key]
        self._rows[ticket.key] = replace(old,offset=dest.offset,base=dest.base,flights=0) if completed else replace(old,flights=0)
        if completed:
            self.compacted_bytes += old.size

    def stats(self, mode, kind, domain="local", *, align=1):
        self._verify(mode,kind,domain)
        if not _positive(align):
            raise ValueError("invalid alignment")
        size = self.units[kind]
        slot = _up(size,self.alignment)
        a = lcm(align,self.alignment)
        paged = self.uses_lcm and slot % a == 0
        length = self.page_bytes if paged and mode not in ('static','scaleup') else slot
        target, intra = 0,0
        domains = self._domains(mode,domain)
        for d in domains:
            chunks,holes = self._layout(mode,kind,d)
            # Free bytes of accessible vacant extents and already-owned pages.
            room = sum(y-x for x,y in holes)
            ownslots = 0
            lo,hi = self._zones(mode,kind,d)
            for (base,chunk), rows in chunks.items():
                if not lo <= base < hi:
                    continue
                if rows[0].kind != kind:
                    # Padding inside occupied foreign slots is a packing loss;
                    # only their empty, typed slots are stranded across bands.
                    intra += sum(b.slot-b.size for b in rows)
                    continue
                room += chunk-sum(b.size for b in rows)
                if paged and rows[0].paged and base % a == 0:
                    ownslots += chunk//slot-len(rows)
            # First fit packs each newly claimed chunk at a fresh aligned address.
            unopened = sum(max(0,(right-_up(left,a)+(_up(length,a)-length))//_up(length,a))
                           for left,right in holes)
            physically = ownslots+unopened*(length//slot)
            intra += room-physically*size
            unopened = min(unopened,self._headroom(mode,kind,d,chunks)//length)
            count = ownslots+unopened*(length//slot)
            if mode == "elastic" and d != domain:
                count = min(count,self._external_room(mode,d,domain)//slot)
            target += count*size
        rows = [b for d in self.capacities for b in self._blocks(d)]
        cap = sum(self.capacities.values())
        occ = sum(b.size for b in rows)
        return Fragmentation(cap,occ,cap-occ,target,intra,cap-occ-target-intra,
            sum(b.size for b in rows if b.pins),sum(b.size for b in rows if b.flights),
            self.compacted_bytes)
