from dataclasses import asdict
import random

import pytest

from superpod_sim.frozen import views as v
from superpod_sim.frozen.engine_api import AllocationDemand
from superpod_sim.policies.alloc_elastic import AllocationArena, make_allocator
from superpod_sim.policies.contracts import Grant, ReclaimPlan, Wait


def regular():
    return AllocationArena({"local":64,"remote":64},{"kv":8,"state":8},
                           alignment=8, lcm_limit=32,borrow_limit_bytes=32)


@pytest.mark.parametrize("mode", ["static","dynamic","scaleup","lru","elastic"])
def test_seeded_pressure_replay(mode):
    def run():
        rng = random.Random(54)
        a = regular()
        keys = []
        evidence = []
        for tick in range(65):
            kind=rng.choice(["kv","state"])
            key=f"r{tick}"
            r = a.reserve(mode,key,kind,8,tick=tick,reclaimable=True,allow_reclaim=True)
            keys=[k for k in keys if k not in r.evicted]
            if r.ok:
                keys.append(key)
            if keys and rng.randrange(5)==0:
                a.touch(rng.choice(keys))
            if keys and rng.randrange(7)==0:
                a.release(keys.pop(rng.randrange(len(keys))))
            f=a.stats(mode,kind)
            assert f.occupied_bytes <= f.capacity_bytes == 128
            assert f.allocatable_bytes+f.intra_unavailable_bytes+f.inter_unavailable_bytes == f.free_bytes
            assert min(f.allocatable_bytes,f.intra_unavailable_bytes,f.inter_unavailable_bytes) >= 0
            evidence.append((asdict(r),asdict(f)))
        return evidence
    assert run() == run()


def test_four_baselines_have_different_access_and_eviction_not_different_budget():
    counts = {}
    for mode in ("static","dynamic","scaleup","lru"):
        a = regular()
        admissions = [a.reserve(mode,f"k{i}","kv",8) for i in range(17)]
        counts[mode] = sum(r.ok for r in admissions)
        assert a.stats(mode,"kv").capacity_bytes == 128
        remote = [r for r in admissions if r.domain=="remote"]
        assert bool(remote) == (mode in ("scaleup","lru"))
    assert counts == {"static":4, "dynamic":8, "scaleup":8, "lru":16}


def test_heterogeneous_lcm_sealed_pages_refuse_fictitious_free_bytes():
    a=AllocationArena({"local":384},{"kv":64,"state":96},alignment=32,
                      lcm_limit=192,borrow_limit_bytes=384)
    for i in range(4):
        assert a.reserve("elastic",str(i),"state",96,reclaimable=True).ok
    a.protect("0",pins=1)
    a.protect("2",inflight=1)
    assert a.release("1") and a.release("3")
    f=a.stats("elastic","kv")
    assert (a.page_bytes,f.free_bytes,f.allocatable_bytes)==(192,192,0)
    assert f.inter_unavailable_bytes==192 and f.pinned_bytes==f.inflight_bytes==96
    assert not a.begin_compact()
    failed=a.reserve("elastic","new","kv",64,allow_reclaim=True)
    assert not failed.ok and failed.reason=="pinned"
    a.protect("0",pins=-1)
    assert a.release("0")
    f=a.stats("elastic","kv")
    assert f.allocatable_bytes==192 and f.inter_unavailable_bytes==96


def test_fenced_compaction_does_not_create_capacity_until_commit():
    a=AllocationArena({"local":384},{"kv":64,"state":96},alignment=32,
                      lcm_limit=192,borrow_limit_bytes=384)
    for i in range(4):
        a.reserve("elastic",str(i),"state",96)
    a.release("1");a.release("3")
    t=a.begin_compact()
    assert t.bytes==96 and t.src_offset != t.dst_offset
    assert not a.release(t.key)
    assert a.stats("elastic","kv").allocatable_bytes==0
    a.finish_compact(t,completed=False)
    assert a.stats("elastic","kv").compacted_bytes==0 and a.stats("elastic","kv").occupied_bytes==192
    t=a.begin_compact()
    a.finish_compact(t,completed=True)
    assert a.stats("elastic","kv").allocatable_bytes==192
    assert a.stats("elastic","kv").compacted_bytes==96
    with pytest.raises(KeyError):
        a.finish_compact(t,completed=True)


def test_slow_loop_changes_entitlement_fast_borrow_is_bounded():
    a=AllocationArena({"local":64},{"kv":8,"state":8},alignment=8,
                      borrow_limit_bytes=8,epoch=10)
    for i in range(5):
        assert a.reserve("elastic",str(i),"kv",8,tick=0).ok
    assert a.quotas["local"]["kv"]==32
    assert not a.reserve("elastic","late","kv",8,tick=9).ok
    assert a.reserve("elastic","late","kv",8,tick=10).ok
    assert a.quotas["local"]["kv"]>32
    assert sum(a.quotas["local"].values())==64


def test_lru_does_not_drop_active_pinned_or_inflight_and_rollback_preserves_victims():
    a=AllocationArena({"local":8,"remote":8},{"kv":4,"state":4})
    for i in range(4):
        a.reserve("lru",str(i),"state" if i%2 else "kv",4,reclaimable=True)
    a.protect("0",pins=1)
    a.protect("1",inflight=1)
    a.touch("2")
    assert not a.reserve("lru","too-big","kv",16,allow_reclaim=True).ok
    assert a.stats("lru","kv").occupied_bytes == 16
    planned=a.preview("lru","next","kv",4,allow_reclaim=True)
    assert planned.evicted == ("3",)
    assert planned == a.reserve("lru","next","kv",4,allow_reclaim=True)
    assert not a.release("1")
    a.protect("1",inflight=-1)
    assert a.release("1")


def test_bound_on_lcm_switches_to_aligned_extents_and_counts_holes():
    a=AllocationArena({"local":50},{"kv":11,"state":13},alignment=2,lcm_limit=24)
    assert not a.uses_lcm
    blocks=[a.reserve("dynamic",str(i),"kv",11,align=8) for i in range(3)]
    assert [b.offset for b in blocks]==[0,16,32]
    a.release("1")
    f=a.stats("dynamic","state",align=8)
    assert f.allocatable_bytes==13
    assert f.intra_unavailable_bytes==f.free_bytes-13
    assert not a.reserve("dynamic","big","state",23,align=8).ok


def test_remote_borrow_is_real_and_global_per_donor():
    a=AllocationArena({"a":32,"b":32,"c":64},{"kv":8},borrow_limit_bytes=8)
    for d in ("a","b"):
        for i in range(4):
            assert a.reserve("elastic",d+str(i),"kv",8,domain=d).domain==d
    x=a.reserve("elastic","x","kv",8,domain="a")
    assert (x.domain,x.borrowed_bytes)==("c",8)
    assert not a.reserve("elastic","y","kv",8,domain="b").ok
    assert a.release("x") and a.reserve("elastic","y","kv",8,domain="b").ok


def test_tiered_proposals_require_no_kernel_ledger_and_select_only_authorized_kind():
    o=lambda x:v.Observed(v.Window(0,1),1,x)
    demand=AllocationDemand("kv",10,2)
    bare=v.L0Bare(o(12),o(2),o(0),o(1),1)
    for m in ("static","dynamic","lru","scaleup"):
        p=make_allocator(m,page_bytes=4)
        assert p.allocate(demand,bare)==ReclaimPlan(2)
        assert p.allocate(AllocationDemand("kv",8,2),bare)==Grant()
    rich=v.L1State(bare.occupied_bytes,bare.free_pages,bare.inflight_bytes,bare.queued_count,
        bare.generation,o((v.StateOccupancy("state",12),)),o(()),o(()),o(()))
    assert make_allocator("elastic",4).allocate(demand,rich)==ReclaimPlan(2,"state")
    assert isinstance(make_allocator("static").allocate(demand,v.L0Bare(o(0),o(0),o(0),o(0),1)),Wait)


def test_recycled_address_rejects_stale_generation_qualified_key():
    a=regular()
    old=a.reserve("dynamic","page:0","kv",8)
    assert a.release("page:0")
    new=a.reserve("dynamic","page:1","kv",8)
    assert new.offset == old.offset
    with pytest.raises(ValueError):
        a.reserve("dynamic","page:0","kv",8)
    with pytest.raises(KeyError):
        a.release("page:0")
    assert a.stats("dynamic","kv").occupied_bytes == 8


@pytest.mark.parametrize("mode",["static","dynamic","lru","scaleup","elastic"])
def test_projected_target_capacity_matches_allocate_to_exhaustion(mode):
    # Independent brute-force oracle for uneven budgets, fallback, alignment,
    # mixed demand sizes, sealed other-type pages, remote gates and held quota.
    import copy
    rng=random.Random(231)
    for trial in range(8):
        a=AllocationArena({"local":rng.randrange(49,90),"remote":rng.randrange(31,90)},
                          {"kv":rng.randrange(3,9),"state":rng.randrange(5,12)},
                          alignment=rng.randrange(1,5),lcm_limit=rng.randrange(5,41),
                          borrow_limit_bytes=rng.randrange(5,18))
        for i in range(19):
            k=rng.choice(["kv","state"])
            a.reserve(mode,str(i),k,rng.randrange(1,13),align=rng.randrange(1,5))
        for k in ("kv","state"):
            for align in (1,4):
                f=a.stats(mode,k,align=align)
                b=copy.deepcopy(a)
                count=0
                while b.reserve(mode,f"check:{count}",k,a.units[k],align=align).ok:
                    count+=1
                assert f.allocatable_bytes==count*a.units[k]
                assert f.free_bytes==f.allocatable_bytes+f.intra_unavailable_bytes+f.inter_unavailable_bytes
                assert min(f.inter_unavailable_bytes,f.intra_unavailable_bytes)>=0


def test_pressure_attribution_is_counterfactual_not_just_any_pin_in_scope():
    a=AllocationArena({"local":16},{"kv":8})
    a.reserve("lru","p","kv",8,reclaimable=True)
    a.reserve("lru","f","kv",8,reclaimable=True)
    a.protect("p",pins=1);a.protect("f",inflight=1)
    assert a.reserve("lru","big","kv",17,allow_reclaim=True).reason=="capacity_or_fragmentation"
    assert a.reserve("lru","both","kv",16,allow_reclaim=True).reason=="pinned_and_inflight"
    assert a.reserve("lru","one","kv",8,allow_reclaim=True).reason=="pinned"


def test_fast_band_borrow_is_charged_separately_from_remote_slot():
    a=regular()
    for i in range(4):
        x=a.reserve("elastic",str(i),"kv",8)
        assert x.borrowed_band_bytes==0
    x=a.reserve("elastic","over","kv",8)
    assert x.borrowed_bytes==0 and x.borrowed_band_bytes==8
