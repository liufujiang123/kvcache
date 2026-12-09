"""Full+Linear prefix selection. Every select_prefix result is a proposal only.

The T1 ReadyBundle conveys *one complete recoverable boundary*, not its raw
pages, owner, token IDs or a guarantee that it will still exist at execution.
LocalReadyEntry means only Full KV. The trusted caller scopes and revalidates
the respective records (including lineage, generation and pins). Prediction
uses synthetic/configured costs and never schedules a completion.

The common-boundary and physical-footprint helpers below are pure *trusted
accounting* helpers. Their detailed input never enters either policy method.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ..frozen.engine_api import ArrivedRequest, ReadyBundle
from ..frozen.views import L1State, L3Full
from .contracts import LocalReadyEntry, RestorePlan, RouteInfo


def _nat(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _nonempty(value, name):
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a nonempty identifier")


def common_boundaries(kv_coverages, checkpoint_sets, *, max_prefix):
    """Enumerate legal token offsets, not nominal per-component hits.

    Trusted issuer supplies one *contiguous* certified KV coverage for EACH
    required Full layer/shard and one set of independently validated concrete
    snapshot offsets for EACH required recurrent layer/shard. A missing
    recurrent shard must supply an empty set, never be dropped. No joining
    different histories on length alone. Zero is the implicit cold fallback.
    """
    limit = _nat(max_prefix, "max_prefix")
    caps = tuple(_nat(i, "KV coverage") for i in kv_coverages)
    sets = tuple({_nat(i, "checkpoint offset") for i in offsets}
                 for offsets in checkpoint_sets)
    if not caps or not sets:
        return ()
    cap = min(limit, min(caps))
    return tuple(sorted(i for i in set.intersection(*sets) if 0 < i <= cap))


@dataclass(frozen=True, slots=True)
class ReplayWork:
    full_hit_tokens: int
    checkpoint_hit_tokens: int
    full_recompute_tokens: int
    linear_recompute_tokens: int

    @property
    def recomputed_tokens(self):
        """Distinct positions with any model recomputation, not layer-token sum."""
        return max(self.full_recompute_tokens, self.linear_recompute_tokens)


def replay_work(input_tokens, chosen_prefix_tokens, *, joint, has_final_logits=False):
    """Work specification for the selected boundary, not measured performance.

    Off: historical KV can be reused locally, but recurrence is rebuilt from
    zero. It is NOT a restorable hybrid prefix. On: only a certified joint
    checkpoint, followed by suffix replay. A joint terminal checkpoint for N
    with no logits cannot reproduce logits by running token N again from N:
    a prior valid boundary (or cold recomputation) is needed. The independent
    path already replays the full recurrent stream, but still charges the last
    Full-layer output when cached KV covers N and no terminal logits exist.
    """
    _nat(input_tokens, "input_tokens")
    b = _nat(chosen_prefix_tokens, "chosen_prefix_tokens")
    if type(joint) is not bool or type(has_final_logits) is not bool or b > input_tokens:
        raise ValueError("invalid replay contract")
    need_terminal = b == input_tokens and b > 0 and not has_final_logits
    if joint and need_terminal:
        raise ValueError("terminal checkpoint without logits: select an earlier boundary")
    suffix = input_tokens - b
    return ReplayWork(b, b if joint else 0, max(suffix, int(need_terminal)),
                      suffix if joint else input_tokens)


@dataclass(frozen=True, slots=True)
class ReuseProfile:
    """Public synthetic model/measurement parameters. Default numbers are NOT 950 data.

    caches_final_logits is a uniform storage contract: true only when every
    certified terminal bundle also materializes usable final logits/hidden.
    """
    kv_ns_per_token: int = 2
    state_ns_per_token: int = 3
    kv_bytes_per_token: int = 64
    checkpoint_bytes: int = 64
    caches_final_logits: bool = False
    terminal_logits_bytes: int = 0  # 0 = size unknown; do not transfer terminal logits

    def __post_init__(self):
        for val in (self.kv_ns_per_token, self.state_ns_per_token,
                    self.kv_bytes_per_token, self.checkpoint_bytes, self.terminal_logits_bytes):
            _nat(val, "profile cost")
        if type(self.caches_final_logits) is not bool:
            raise ValueError("caches_final_logits must be boolean")

    def compute_ns(self, work):
        return (self.kv_ns_per_token * work.full_recompute_tokens
                + self.state_ns_per_token * work.linear_recompute_tokens)


@dataclass(frozen=True, slots=True)
class LocationCost:
    """Static per-location transfer *class*, not a binding to any raw path.

    Apply only to homogeneous sources for which this class is calibrated and
    the issuer can supply suitable routes scoped to this recovery. A class
    match is a cost estimate, never permission to copy from that candidate.
    """
    location: str
    plane: str
    direction: str
    setup_ns: int = 0
    reshard_ns: int = 0
    overlap_ns: int = 0

    def __post_init__(self):
        for val in (self.location, self.plane, self.direction):
            _nonempty(val, "location/route class")
        for val in (self.setup_ns, self.reshard_ns, self.overlap_ns):
            _nat(val, "location cost")


class IndependentReuse:
    """A1 ablation: local Full KV; never recover remote or recurrent state."""
    tier = "L1_state"
    role = "reuse"

    def select_prefix(self, request: ArrivedRequest, ready_bundles: tuple[LocalReadyEntry, ...],
                      routes: tuple, views: L1State) -> RestorePlan:
        if type(views) is not L1State:
            raise ValueError("independent reuse requires exactly L1 and no routes")
        if any(type(entry) is not LocalReadyEntry for entry in ready_bundles):
            raise TypeError("independent reuse accepts only local KV projections")
        choices = [i for i in ready_bundles if 0 < i.prefix_tokens <= request.input_tokens]
        if not choices:
            return RestorePlan()
        return RestorePlan(min(choices, key=lambda x: (-x.prefix_tokens, x.bundle_id)).bundle_id)


@dataclass(frozen=True, slots=True)
class JointReuse:
    """L3 policy; cost and longest compare the SAME legal, reachable bundles."""
    tier = "L3_full"
    role = "reuse"
    local_location: str
    mode: str = "cost"
    profile: ReuseProfile = ReuseProfile()
    locations: tuple[LocationCost, ...] = ()

    def __post_init__(self):
        _nonempty(self.local_location, "local_location")
        if self.mode not in ("cost", "longest"):
            raise ValueError("mode must be cost or longest")
        if type(self.profile) is not ReuseProfile or type(self.locations) is not tuple:
            raise ValueError("immutable reuse profile and cost classes required")
        names = tuple(row.location for row in self.locations)
        if len(set(names)) != len(names) or self.local_location in names:
            raise ValueError("calibrate each remote location once")

    def select_prefix(self, request: ArrivedRequest, ready_bundles: tuple[ReadyBundle, ...],
                      routes: tuple[RouteInfo, ...], views: L3Full) -> RestorePlan:
        if type(views) is not L3Full:
            raise ValueError("joint reuse requires exactly L3")
        if any(type(row) is not ReadyBundle for row in ready_bundles):
            raise TypeError("joint recovery needs certified bundles, never local KV only")
        if any(type(row) is not RouteInfo for row in routes):
            raise TypeError("use fabric-issued route info")
        profile, n = self.profile, request.input_tokens
        costs = {row.location: row for row in self.locations}
        # Join only request-scoped ReadyBundle IDs to ATTACHED status. The
        # global index alone is never proof of content/tenant compatibility.
        locations = {}
        for row in views.global_prefix_index.value:
            if row.ready:
                locations.setdefault(row.prefix_id, set()).add(row.location_id)
        # Traffic is recent observed work, not oracle queue delay. Use matching
        # plane/direction ONLY. Lack of telemetry contributes 0 extra delay.
        queue = {}
        for bucket in views.traffic_by_plane_direction.value:
            key = (bucket.plane_id, bucket.direction)
            queue[key] = queue.get(key, 0) + bucket.inflight_bytes
        # The cold option wins cost ties: no restore, pins or gratuitous DMA.
        cold = profile.compute_ns(replay_work(n, 0, joint=True))
        best = (cold, 0, "") if self.mode == "cost" else (0, cold, "")
        chosen = None
        for bundle in ready_bundles:
            b, ident = bundle.prefix_tokens, bundle.bundle_id
            if not 0 < b <= n or (b == n and not profile.caches_final_logits):
                continue
            # One opaque handle must resolve unambiguously. Multiple physical
            # replicas need distinct authorized bundle handles; we do not invent them.
            locs = locations.get(ident, ())
            if len(locs) != 1:
                continue
            loc = next(iter(locs))
            suffix = profile.compute_ns(replay_work(n, b, joint=True,
                                                     has_final_logits=profile.caches_final_logits))
            extra = 0
            if loc != self.local_location:
                cls = costs.get(loc)
                if cls is None or (b == n and not profile.terminal_logits_bytes):
                    continue
                bws = [r.conservative_bw for r in routes
                       if r.plane == cls.plane and r.direction == cls.direction
                       and r.conservative_bw > 0]
                if not bws:
                    continue
                # Only the frozen four route attributes are available; no
                # path inference. Use the MIN matching positive rate rather
                # than attach this candidate to the fastest unrelated token.
                # Ambiguous/nonpositive route classes fail closed.
                if any(r.conservative_bw <= 0 for r in routes
                       if r.plane == cls.plane and r.direction == cls.direction):
                    continue
                bw = min(bws)
                payload = (b * profile.kv_bytes_per_token + profile.checkpoint_bytes
                           + (profile.terminal_logits_bytes if b == n else 0))
                wire = (1_000_000_000 * (payload + queue.get((cls.plane, cls.direction), 0))
                        + bw - 1) // bw
                extra = max(0, cls.setup_ns + wire - cls.overlap_ns) + cls.reshard_ns
            total = extra + suffix
            # Select lower cost, then longer prefix, then opaque bundle handle.
            # Opaque route token strings are never used for ranking.
            rank = ((total, -b, ident) if self.mode == "cost" else (-b, total, ident))
            if self.mode == "cost" and total >= cold:
                continue
            if rank < best:
                best, chosen = rank, ident
        return RestorePlan(chosen)


@dataclass(frozen=True, slots=True)
class AdmissionQuote:
    expected_uses: Fraction
    next_boundary_ns: int
    restore_ns: int                 # includes suffix, fetch, queue, re-shard
    snapshot_ns: int
    migration_ns: int
    incremental_bytes: int          # actual new backing, not logical prefix bytes

    def __post_init__(self):
        if type(self.expected_uses) not in (int, Fraction) or self.expected_uses < 0:
            raise ValueError("expected uses is a nonnegative rational prediction")
        for val in (self.next_boundary_ns, self.restore_ns, self.snapshot_ns,
                    self.migration_ns, self.incremental_bytes):
            _nat(val, "cost or size")

    @property
    def net_ns(self):
        return (self.expected_uses * (self.next_boundary_ns - self.restore_ns)
                - self.snapshot_ns - self.migration_ns)

    def rank(self):
        """None = reject. Otherwise maximize rank; a free positive entry goes first."""
        if self.net_ns <= 0:
            return None
        return (self.incremental_bytes == 0,
                Fraction(self.net_ns, self.incremental_bytes or 1))


@dataclass(frozen=True, slots=True)
class PhysicalPage:
    """Trusted present-state backing. External references/leases exclude release."""
    page_id: str
    nbytes: int
    held_elsewhere: bool = False

    def __post_init__(self):
        _nonempty(self.page_id, "page_id")
        if _nat(self.nbytes, "page size") == 0 or type(self.held_elsewhere) is not bool:
            raise ValueError("positive physical bytes and boolean hold required")


@dataclass(frozen=True, slots=True)
class CachedBoundary:
    """Trusted cache dependency graph, NOT a policy view or ReadyBundle extension.

    parents are actual prerequisites, not simply shorter matching prefixes.
    marginal_loss_ns is expected incremental loss for distinct demand classes.
    Do not sum overlapping alternative benefits for the same demand twice;
    callers with alternative fallbacks should supply demand classes instead.
    """
    bundle_id: str
    pages: tuple[str, ...]
    marginal_loss_ns: int
    parents: tuple[str, ...] = ()
    held: bool = False

    def __post_init__(self):
        _nonempty(self.bundle_id, "bundle_id")
        _nat(self.marginal_loss_ns, "marginal loss")
        if type(self.held) is not bool:
            raise ValueError("held must be boolean")


@dataclass(frozen=True, slots=True)
class DemandAlternatives:
    """One disjoint demand class. Savings vs. cold for each alternative (ns)."""
    uses: int | Fraction
    alternatives: tuple[tuple[str, int], ...]

    def __post_init__(self):
        if type(self.uses) not in (int, Fraction) or self.uses < 0:
            raise ValueError("uses must be nonnegative rational")
        for ident, saved in self.alternatives:
            _nonempty(ident, "boundary")
            _nat(saved, "saved cost")


@dataclass(frozen=True, slots=True)
class EvictionQuote:
    bundle_ids: tuple[str, ...]       # invalidated closure; NEVER policy input
    released_pages: tuple[str, ...]   # trusted revalidation still mandatory
    released_bytes: int
    lost_ns: Fraction

    def rank(self):
        """Choose smallest ns per actually reclaimable byte; never rank zero."""
        if not self.released_bytes:
            return None
        return Fraction(self.lost_ns, self.released_bytes)


def eviction_quote(pages, boundaries, roots, *, demand_classes=None):
    """Quote a proposed victim group (single or batch) in one deterministic snapshot.

    This is an accounting utility for the trusted executor, not a second
    reclaim API or action. Remove dependent boundaries transitively. A
    physical backing frees once *only* if no surviving entry or external
    lease shares it. A held bundle vetoes invalidation of its closure.
    """
    pages, boundaries, roots = tuple(pages), tuple(boundaries), frozenset(roots)
    backing = {p.page_id: p for p in pages}
    entries = {r.bundle_id: r for r in boundaries}
    if len(backing) != len(pages) or len(entries) != len(boundaries):
        raise ValueError("nonunique backing or boundary ID")
    if not roots or not roots.issubset(entries):
        raise ValueError("roots must be current boundaries")
    children = {ident: [] for ident in entries}
    indegree = {}
    for r in boundaries:
        if not set(r.pages).issubset(backing) or not set(r.parents).issubset(entries):
            raise ValueError("missing physical or logical dependency")
        parents = set(r.parents)
        indegree[r.bundle_id] = len(parents)
        for ident in parents:
            children[ident].append(r.bundle_id)
    # DAG check and propagation in one pass. No recursion depth limit.
    todo = [ident for ident, degree in indegree.items() if degree == 0]
    lost, count = set(roots), 0
    while todo:
        parent = todo.pop()
        count += 1
        for child in children[parent]:
            if parent in lost:
                lost.add(child)
            indegree[child] -= 1
            if indegree[child] == 0:
                todo.append(child)
    if count != len(entries):
        raise ValueError("cyclic dependency graph")
    if any(entries[k].held for k in lost):
        return None
    touched = {p for k in lost for p in entries[k].pages}
    retained = {p for k, r in entries.items() if k not in lost for p in r.pages}
    freed = tuple(sorted(p for p in touched - retained if not backing[p].held_elsewhere))
    loss = Fraction(0)
    if demand_classes is None:
        loss += sum(entries[k].marginal_loss_ns for k in lost)
    else:
        for demand in demand_classes:
            if any(k not in entries for k, _ in demand.alternatives):
                raise ValueError("missing demand alternative")
            before = max((c for _, c in demand.alternatives), default=0)
            after = max((c for k, c in demand.alternatives if k not in lost), default=0)
            loss += demand.uses * (before - after)
    return EvictionQuote(tuple(sorted(lost)), freed, sum(backing[p].nbytes for p in freed), loss)


def choose_admission(offers, *, available_bytes):
    """Choose one positive marginal offer that fits. Reprice after every commit.

    offers: iterable of (opaque offer ID, AdmissionQuote), not raw cache
    objects. Repricing ensures shared bytes are not double charged. Exact
    rational comparisons; policy decision is independent of input ordering.
    """
    _nat(available_bytes, "available capacity")
    choices, seen = [], set()
    for ident, quote in offers:
        _nonempty(ident, "offer ID")
        if ident in seen or type(quote) is not AdmissionQuote:
            raise ValueError("require a distinct ID and exact admission quote")
        seen.add(ident)
        rank = quote.rank()
        if rank is not None and quote.incremental_bytes <= available_bytes:
            choices.append((-int(rank[0]), -rank[1], -quote.net_ns, ident))
    return min(choices)[-1] if choices else None


def choose_eviction(quotes, *, target_bytes):
    """Rank current victim groups; require the actual physical target in one group.

    No prefix/page ledger is passed to a policy: quotes are trusted simulation
    side calculations. The trusted caller enumerates legal groups, including
    multi-root groups, and passes their physical-release/benefit quotes.
    This does not claim a global combinatorial optimum over unoffered groups.
    For a fixed byte shortfall, minimize total expected lost time BEFORE
    preferring a better ns/B ratio: arbitrarily removing a much larger group
    for a slightly better ratio could destroy valuable unaffected prefixes.
    """
    if _nat(target_bytes, "reclamation target") == 0:
        raise ValueError("reclamation target must be positive")
    best = None
    for q in quotes:
        if q is None or q.released_bytes < target_bytes:
            continue
        key = (q.lost_ns, q.rank(), len(q.bundle_ids), q.bundle_ids, q.released_pages)
        if best is None or key < best[0]:
            best = key, q
    return best[1] if best else None


def replacement_for(offer, quotes, *, available_bytes, keep_pages=(), keep_boundaries=()):
    """Joint admission/eviction: reject, admit, or replace a supplied closure.

    Return (accepted, victim quote or None). The incoming bundle must NOT
    destroy its own prerequisites or 'reuse' shared pages just freed. A new
    entry is profitable only if its *net* benefit exceeds simultaneous loss.
    For interacting demand classes, offer must quote incremental value vs
    the surviving alternatives (not the cold path unless actually cold).
    No side effects: source generation, scope, leases and capacity must be
    rechecked atomically by the trusted caller before publication/release.
    """
    if type(offer) is not AdmissionQuote:
        raise TypeError("an AdmissionQuote is required")
    _nat(available_bytes, "available capacity")
    if offer.rank() is None:
        return False, None
    shortfall = offer.incremental_bytes - available_bytes
    if shortfall <= 0:
        return True, None
    pages, ids = set(keep_pages), set(keep_boundaries)
    eligible = (q for q in quotes if q is not None
                and not pages.intersection(q.released_pages)
                and not ids.intersection(q.bundle_ids))
    victim = choose_eviction(eligible, target_bytes=shortfall)
    if victim is None or offer.net_ns <= victim.lost_ns:
        return False, None
    return True, victim
