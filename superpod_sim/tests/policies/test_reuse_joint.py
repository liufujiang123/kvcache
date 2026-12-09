"""Full+Linear: replay from a legal checkpoint, not a component-wise max hit."""
from dataclasses import replace
from fractions import Fraction

import pytest

from superpod_sim.frozen import views as v
from superpod_sim.frozen.engine_api import ArrivedRequest, ReadyBundle
from superpod_sim.policies.contracts import LocalReadyEntry, RouteInfo
from superpod_sim.policies.reuse_joint import (
    AdmissionQuote, CachedBoundary, DemandAlternatives, IndependentReuse, JointReuse,
    LocationCost, PhysicalPage, ReuseProfile, common_boundaries, eviction_quote,
    replay_work,
)
from superpod_sim.simkernel.kernel import SimKernel


def view(locations=(), traffic=()):
    snapshot = SimKernel().view("L3_full", generation=1, window_ns=1,
                                ready_prefixes=tuple(v.PrefixStatus(*r) for r in locations))
    return replace(snapshot, traffic_by_plane_direction=replace(
        snapshot.traffic_by_plane_direction, value=tuple(v.TrafficBucket(*t) for t in traffic)))


def test_checkpoint_intersection_is_exact_and_all_shards_required():
    # Full KV to 192, checkpoints at 128/256; 192/256 are not hits.
    assert common_boundaries([192], [{128, 256}], max_prefix=320) == (128,)
    # Independent 'best' offsets on two recurrent shards cannot be combined.
    assert common_boundaries([192, 224], [{128, 256}, {64, 192}], max_prefix=320) == ()
    assert common_boundaries([192], [{128}, set()], max_prefix=320) == ()
    assert common_boundaries([7050, 7090], [{6656, 6912, 7168}, {6912, 7168}],
                             max_prefix=7050) == (6912,)
    work = replay_work(7050, 6912, joint=True)
    assert (work.full_hit_tokens, work.checkpoint_hit_tokens, work.recomputed_tokens) == (6912, 6912, 138)


def test_joint_requires_certified_bundle_and_unambiguous_location():
    policy = JointReuse("here")
    request = ArrivedRequest("r", 0, 100)
    statuses = (("good", "here", True), ("not-in-bundles", "here", True),
                ("not-ready", "here", False))
    issued = (ReadyBundle("good", 32), ReadyBundle("not-ready", 97), ReadyBundle("no-status", 98))
    assert policy.select_prefix(request, issued, (), view(statuses)).bundle_id == "good"
    v2 = view((("good", "here", True), ("good", "elsewhere", True)))
    assert policy.select_prefix(request, issued, (), v2).bundle_id is None


def test_local_kv_baseline_is_not_a_checkpoint_hit():
    request = ArrivedRequest("r", 0, 200)
    local = SimKernel().view("L1_state", generation=2, window_ns=1)
    policy = IndependentReuse()
    choice = policy.select_prefix(request, (LocalReadyEntry("e", 192),), (), local)
    assert choice.bundle_id == "e"
    work = replay_work(200, 192, joint=False)
    assert (work.full_hit_tokens, work.checkpoint_hit_tokens) == (192, 0)
    assert (work.full_recompute_tokens, work.linear_recompute_tokens, work.recomputed_tokens) == (8, 200, 200)
    with pytest.raises(TypeError):
        policy.select_prefix(request, (ReadyBundle("wrong-type", 192),), (), local)
    with pytest.raises(ValueError):
        policy.select_prefix(request, (), (), view())  # L3 is an L1 subtype, but unauthorized.


def test_terminal_logits_need_prior_safe_checkpoint_not_blind_n_minus_one():
    req = ArrivedRequest("r", 0, 128)
    rows = (ReadyBundle("full", 128), ReadyBundle("earlier", 64))
    v3 = view((("full", "here", True), ("earlier", "here", True)))
    assert JointReuse("here").select_prefix(req, rows, (), v3).bundle_id == "earlier"
    assert JointReuse("here").select_prefix(req, rows[:1], (), v3).bundle_id is None
    assert JointReuse("here", profile=ReuseProfile(caches_final_logits=True)).select_prefix(
        req, rows, (), v3).bundle_id == "full"
    full = replay_work(128, 128, joint=True, has_final_logits=True)
    assert full.recomputed_tokens == 0
    with pytest.raises(ValueError, match="earlier"):
        replay_work(128, 128, joint=True)
    assert replay_work(128, 128, joint=False).full_recompute_tokens == 1


def test_same_candidates_longest_vs_cost_and_falsifiable_switch():
    n = 100
    req = ArrivedRequest("r", 0, n)
    v3 = view((("L", "here", True), ("R", "there", True)))
    busy = view((("L", "here", True), ("R", "there", True)), (("p", "rx", 1000),))
    p = JointReuse("here", profile=ReuseProfile(kv_ns_per_token=2, state_ns_per_token=3,
                                                kv_bytes_per_token=1, checkpoint_bytes=5),
                  locations=(LocationCost("there", "p", "rx", reshard_ns=2),))
    valid = (ReadyBundle("L", 50), ReadyBundle("R", 90))
    fast = (RouteInfo("opaque route", "p", "rx", 10**9),)
    slow = (RouteInfo("opaque route", "p", "rx", 10**8),)
    # Local=250; remote=50 tail+2 reshard+95 wire. Queue/slow BW flips ordering.
    assert p.select_prefix(req, valid, fast, v3).bundle_id == "R"
    assert p.select_prefix(req, valid, fast, busy).bundle_id == "L"
    assert p.select_prefix(req, valid, slow, v3).bundle_id == "L"
    assert replace(p, mode="longest").select_prefix(req, valid, slow, v3).bundle_id == "R"
    assert p.select_prefix(req, valid[1:], slow, v3).bundle_id is None  # remote is worse than cold
    assert replace(p, mode="longest").select_prefix(req, valid, (), v3).bundle_id == "L"
    # Token spelling is irrelevant; fields alone carry the path class and rate.
    assert p.select_prefix(req, valid, (RouteInfo("there->here:very-fast", "q", "rx", 10**12),),
                           v3).bundle_id == "L"
    assert p.select_prefix(req, valid, (RouteInfo("tok", "p", "tx", 10**12),), v3).bundle_id == "L"
    assert p.select_prefix(req, valid, (RouteInfo("tok", "p", "rx", 0),), v3).bundle_id == "L"
    assert p.select_prefix(req, tuple(reversed(valid)), fast, v3).bundle_id == "R"


def test_admission_is_relative_to_next_complete_boundary_not_cold():
    # 1.5 uses * (120-70) ns - 20 snapshot - 5 migration = 50 ns for 100 new bytes.
    q = AdmissionQuote(Fraction(3, 2), 120, 70, 20, 5, 100)
    assert (q.net_ns, q.rank()) == (50, (False, Fraction(1, 2)))
    assert replace(q, incremental_bytes=50).rank() > q.rank()
    assert replace(q, incremental_bytes=0).rank() > q.rank()
    assert replace(q, next_boundary_ns=80).rank() is None
    assert replace(q, expected_uses=0).rank() is None


def test_eviction_prices_actual_free_pages_descendants_and_lost_fallbacks():
    # A and its child B share i with C (which survives). i cannot be reclaimed.
    pages = tuple(PhysicalPage(k, n) for k, n in (("i", 128), ("a", 64), ("b", 32), ("c", 16)))
    pages += (PhysicalPage("x", 64, True),)  # P/D or active external lease
    entries = (CachedBoundary("A", ("i", "a", "a", "x"), 10),
               CachedBoundary("B", ("i", "b"), 8, parents=("A",)),
               CachedBoundary("C", ("i", "c"), 6))
    q = eviction_quote(pages, entries, ("A",))
    assert q.bundle_ids == ("A", "B") and q.released_pages == ("a", "b")
    assert (q.released_bytes, q.lost_ns, q.rank()) == (96, 18, Fraction(18, 96))
    loss = (DemandAlternatives(2, (("A", 10), ("B", 30), ("C", 25))),)
    assert eviction_quote(pages, entries, ("A",), demand_classes=loss).lost_ns == 10
    # Removing multiple roots as a unit frees shared backing once.
    batch = eviction_quote(pages, entries, ("A", "C"))
    assert batch.released_bytes == 128 + 64 + 32 + 16
    assert eviction_quote(pages, (entries[0], replace(entries[1], held=True), entries[2]),
                          ("A",)) is None


def test_eviction_refuses_zero_savings_and_corrupt_dependency_graph():
    pages = (PhysicalPage("s", 4096),)
    entries = (CachedBoundary("A", ("s",), 5), CachedBoundary("B", ("s",), 10))
    assert eviction_quote(pages, entries, ("A",)).rank() is None
    assert eviction_quote(pages, entries, ("A", "B")).released_bytes == 4096
    with pytest.raises(ValueError, match="cyclic"):
        eviction_quote(pages, (replace(entries[0], parents=("B",)), replace(entries[1], parents=("A",))),
                       ("A",))
    with pytest.raises(ValueError, match="missing"):
        eviction_quote(pages, (replace(entries[0], parents=("unknown",)),), ("A",))


def test_admission_eviction_and_joint_replacement_are_deterministic():
    from superpod_sim.policies.reuse_joint import choose_admission, choose_eviction, replacement_for
    offer = AdmissionQuote(1, 100, 65, 10, 5, 64)  # 20 ns net gain, 64 new bytes
    offers = (("gain", offer), ("shared", replace(offer, incremental_bytes=0)),
              ("unprofitable", replace(offer, migration_ns=100)))
    assert choose_admission(offers, available_bytes=63) == "shared"
    assert choose_admission(tuple(reversed(offers)), available_bytes=64) == "shared"
    assert choose_admission(offers[:1], available_bytes=63) is None
    pages = (PhysicalPage("p", 64), PhysicalPage("q", 128), PhysicalPage("r", 8))
    entries = (CachedBoundary("A", ("p",), 10), CachedBoundary("B", ("q",), 22),
               CachedBoundary("C", ("r",), 2))
    a,b,c = (eviction_quote(pages, entries, (x,)) for x in "ABC")
    assert choose_eviction((a,b,c), target_bytes=64) == a
    assert choose_eviction((c,b,a), target_bytes=64) == a
    assert choose_eviction((c,b,a), target_bytes=129) is None
    assert replacement_for(offer, (a,b,c), available_bytes=0) == (True, a)
    # Protecting A's actual backing would force eviction of B, whose 22 ns loss exceeds net gain.
    assert replacement_for(offer, (a,b,c), available_bytes=0, keep_pages=("p",)) == (False,None)
    assert replacement_for(offer, (a,b,c), available_bytes=0, keep_boundaries=("A",)) == (False,None)
    assert replacement_for(offer, (), available_bytes=64) == (True,None)
    assert replacement_for(replace(offer, snapshot_ns=20), (a,), available_bytes=0) == (False,None)


def test_remote_terminal_logits_are_never_transferred_for_free():
    p = JointReuse("here", profile=ReuseProfile(kv_bytes_per_token=1, checkpoint_bytes=8,
                                                caches_final_logits=True),
                  locations=(LocationCost("there", "p", "out"),))
    req, ready = ArrivedRequest("r", 0, 100), (ReadyBundle("remote", 100),)
    links = (RouteInfo("issued", "p", "out", 10**9),)
    v3 = view((("remote", "there", True),))
    # Unknown transfer size fails closed; 20 extra bytes fit, 1KB does not beat cold.
    assert p.select_prefix(req, ready, links, v3).bundle_id is None
    for size, expected in [(20, "remote"), (1024, None)]:
        p2 = replace(p, profile=replace(p.profile, terminal_logits_bytes=size))
        assert p2.select_prefix(req, ready, links, v3).bundle_id == expected
