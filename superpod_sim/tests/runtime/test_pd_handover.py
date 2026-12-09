from dataclasses import replace

import pytest

from superpod_sim.frozen.engine_api import Completed, CopyMode, CopyPlan, Lifecycle, Pending, Phase
from superpod_sim.runtime.pd_handover import HandoverStatus, PDHandover, ShardTransfer
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.simkernel.transfers import Leg, Route
from superpod_sim.truthstate.store import StateKey, TruthState


MODE = CopyMode.REGISTERED_ASYNC
CANCEL = "request-cancel"


def setup():
    sim = SimKernel()
    sim.add_bandwidth("ub", 10**9)
    sim.add_slots("dma", 1)
    sim.add_memory("srcmem", 64)
    sim.add_memory("dstmem", 64)
    for loc in ("p0", "p1"):
        sim.register_route(Route(f"{loc}-d", loc, "d0", MODE,
                                 (Leg((("ub", 1),), (("dma", 1),)),)))
    store = TruthState()
    return sim, store, PDHandover(sim, store)


def pair(sim, store, *, idx=0, nbytes=10, generation=0, position="rope/a"):
    k = StateKey("model/v1", "tp2", "domain", position, "fp3", f"layer/r{idx}", generation,
                 f"p{idx}")
    dst = replace(k, layout_version="tp1", location_id="d0")
    src_alloc = sim.Alloc("srcmem", nbytes, 1)
    dst_alloc = sim.Alloc("dstmem", nbytes, 1)
    store.reserve(k, "P", src_alloc, nbytes=nbytes)
    store.begin_write(k)
    store.complete_write(k)
    store.reserve(dst, "D", dst_alloc, nbytes=nbytes)
    plan = CopyPlan(k.location_id, dst.location_id, nbytes, 0, (CANCEL,), f"p{idx}-d", MODE)
    return ShardTransfer(k, dst, plan), src_alloc, dst_alloc


def launch(pd, parts, **kwargs):
    return pd.start("req", "P", "D", parts,
                    required_targets=tuple(dict.fromkeys(p.target_key for p in parts)), **kwargs)


def test_all_shards_fenced_then_validate_exact_target_ack_and_p1_decode_readiness():
    sim, store, pd = setup()
    one, *_ = pair(sim, store, position="full/rope")
    two, *_ = pair(sim, store, idx=1, position="linear/checkpoint")
    acks, committed = [], []
    ticket = launch(pd, (one, two), on_ready=acks.append, on_commit=committed.append)
    for part in (one, two):
        assert store.get(part.source_key).lifecycle is Lifecycle.READY
        assert store.get(part.target_key).lifecycle is Lifecycle.WRITING
        assert store.get(part.target_key).owner is None
        assert store.get(part.target_key).pins == 1
        assert store.get(part.target_key).in_flight
    with pytest.raises(ValueError, match="in-flight"):
        store.tombstone(one.target_key)
    sim.run(10)
    assert sim.FenceState("copy:0") == Completed(10)
    assert sim.FenceState("copy:1") == Pending()
    assert acks == []
    with pytest.raises(AssertionError, match="ACK"):
        pd.assert_decode_ready(ticket)
    sim.run()
    ack, = acks
    assert pd.status(ticket) == HandoverStatus.WAITING_ACK
    for part in (one, two):
        assert store.get(part.source_key).owner == "P"
        assert store.get(part.target_key).lifecycle is Lifecycle.WRITING
        assert store.get(part.target_key).owner is None
        assert not store.get(part.target_key).in_flight
        assert store.get(part.target_key).pins == 1
    assert not pd.acknowledge(replace(ack, target_owner="not-D"))
    assert not pd.acknowledge(replace(ack, target_keys=(one.target_key,)))
    assert not pd.acknowledge(replace(ack, fences=(("copy:0", 11), ack.fences[1])))
    assert committed == []
    assert pd.acknowledge(ack) and not pd.acknowledge(ack)
    assert committed == [ticket]
    for part in (one, two):
        assert store.get(part.source_key).owner is None
        assert store.get(part.target_key).owner == "D"
        assert store.get(part.target_key).pins == 0
        with pytest.raises(AssertionError, match="not ready"):
            store.pin(part.source_key)
    ready = pd.assert_decode_ready(ticket)
    result = []
    sim.device_op("decode", compute_ns=2, ready_copies=ready, on_complete=result.append)
    sim.run()
    assert len(result) == 1
    assert_byte_conservation(sim)


def test_manifest_checks_missing_coverage_overlap_model_domain_and_rank_location():
    sim, store, pd = setup()
    one, *_ = pair(sim, store)
    two, *_ = pair(sim, store, idx=1)
    with pytest.raises(ValueError, match="manifest"):
        pd.start("req", "P", "D", (one,), required_targets=(one.target_key, two.target_key))
    with pytest.raises(ValueError, match="gap or overlap"):
        launch(pd, (replace(one, target_offset_bytes=2),))
    with pytest.raises(ValueError, match="entire"):
        launch(pd, (replace(one, plan=replace(one.plan, bytes=9)),))
    with pytest.raises(ValueError, match="lineage"):
        launch(pd, (replace(one, target_key=replace(one.target_key, sharing_domain="wrong")),))
    with pytest.raises(ValueError, match="locations"):
        launch(pd, (replace(one, plan=replace(one.plan, src="p1")),))
    assert store.get(one.target_key).lifecycle is Lifecycle.RESERVED
    assert store.get(one.source_key).pins == 0


def test_two_source_parts_to_one_target_need_all_fences_and_explicit_offsets():
    sim, store, pd = setup()
    one, *_ = pair(sim, store)
    two, *_ = pair(sim, store, idx=1)
    acks = []
    first = replace(one, plan=replace(one.plan, bytes=4))
    second = replace(two, target_key=one.target_key, plan=replace(two.plan, bytes=6),
                     target_offset_bytes=4, source_offset_bytes=4)
    ticket = launch(pd, (first, second), on_ready=acks.append)
    sim.run(4)
    assert not acks
    sim.run()
    assert pd.acknowledge(acks[0])
    assert len(pd.assert_decode_ready(ticket)) == 2


@pytest.mark.parametrize("tick, expected_status", [(3, "cancelled"), (10, "completed")])
def test_abort_drains_c2_and_final_fence_still_wins_its_individual_tie(tick, expected_status):
    sim, store, pd = setup()
    part, source, dest = pair(sim, store)
    aborted, acks = [], []

    def after_abort(ticket):
        assert sim.copy_status("copy:0") == expected_status
        assert store.get(part.target_key).lifecycle is Lifecycle.TOMBSTONE
        sim.Free(dest)
        aborted.append(ticket)

    ticket = launch(pd, (part,), on_abort=after_abort, on_ready=acks.append)
    with pytest.raises(ValueError, match="pinned"):
        sim.Free(dest)
    assert not pd.abort(ticket, "unlisted")
    assert pd.abort(ticket, CANCEL, at_ns=tick)
    assert pd.status(ticket) is HandoverStatus.IN_FLIGHT
    sim.run()
    assert pd.status(ticket) is HandoverStatus.ABORTED
    assert aborted == [ticket] and acks == []
    assert store.get(part.source_key).owner == "P"
    assert sim.resources.allocations[source].pins == 0
    assert sim.resources.memory["dstmem"].used == 0
    assert sim.resources.slots["dma"].used == 0
    assert sim.record.resource_bytes["ub"] == tick
    assert sim.FenceState("copy:0") == (Completed(tick) if expected_status == "completed" else Pending())
    with pytest.raises(AssertionError, match="ACK"):
        pd.assert_decode_ready(ticket)
    assert_byte_conservation(sim)


def test_cancel_after_fence_before_ack_then_old_ack_cannot_touch_new_generation():
    sim, store, pd = setup()
    part, source, dest = pair(sim, store)
    pin = store.pin(part.source_key)
    old_acks, new_acks = [], []
    old = launch(pd, (part,), on_ready=old_acks.append, on_abort=lambda _: sim.Free(dest))
    sim.run()
    assert pd.abort(old, CANCEL)
    sim.run()
    assert pd.status(old) == HandoverStatus.ABORTED
    assert not pd.acknowledge(old_acks[0])
    assert store.release(pin)
    store.tombstone(part.source_key)
    sim.Free(source)
    next_part, *_ = pair(sim, store, generation=1)
    next_pin = store.pin(next_part.source_key)
    new = launch(pd, (next_part,), on_ready=new_acks.append)
    sim.run()
    assert not pd.acknowledge(old_acks[0])
    assert not store.release(pin)
    assert store.get(next_part.source_key).pins == 2
    assert store.get(next_part.source_key).owner == "P"
    assert pd.acknowledge(new_acks[0])
    assert pd.status(new) == HandoverStatus.COMMITTED
    assert store.get(next_part.target_key).owner == "D"
    assert store.get(next_part.source_key).pins == 1
    assert store.release(next_pin)


def test_invalid_later_route_drains_earlier_authorized_copy_and_keeps_source():
    sim, store, pd = setup()
    one, _, dst1 = pair(sim, store)
    two, _, dst2 = pair(sim, store, idx=1)
    aborted = []
    def clean(ticket):
        sim.Free(dst1)
        sim.Free(dst2)
        aborted.append(ticket)
    bad = replace(two, plan=replace(two.plan, route_token="not-issued-by-fabric"))
    ticket = launch(pd, (one, bad), on_abort=clean)
    sim.run()
    assert pd.status(ticket) == HandoverStatus.ABORTED
    assert "fabric token" in pd.failure_reason(ticket)
    assert aborted == [ticket]
    assert all(store.get(p.source_key).owner == "P" for p in (one, two))
    assert sim.copy_status("copy:0") == "cancelled"
    assert sim.resources.memory["dstmem"].used == 0


def test_already_scheduled_same_tick_target_ack_wins_transaction_abort():
    sim, store, pd = setup()
    part, *_ = pair(sim, store)
    acks, committed, aborted = [], [], []
    ticket = launch(pd, (part,), on_ready=acks.append, on_commit=committed.append,
                    on_abort=aborted.append)
    sim.run()
    ack, = acks
    tick = sim.now_ns + 3
    # Deliberately give abort dispatch the earlier sequence number.
    assert pd.abort(ticket, CANCEL, at_ns=tick)
    sim.schedule(tick, Phase.COMPLETE_RELEASE, lambda: pd.acknowledge(ack))
    sim.run()
    assert committed == [ticket] and not aborted
    assert pd.status(ticket) is HandoverStatus.COMMITTED
    assert not store.get(part.target_key).in_flight
    pd.assert_decode_ready(ticket)


@pytest.mark.parametrize("cancel", [False, True])
def test_bounded_waves_never_launch_unsent_parts_after_abort(cancel):
    sim, store, pd = setup()
    one, *_ = pair(sim, store)
    two, *_ = pair(sim, store, idx=1)
    acks = []
    ticket = launch(pd, (one, two), on_ready=acks.append, max_inflight=1)
    assert store.get(two.source_key).pins == 1
    with pytest.raises(KeyError):
        sim.copy_status("copy:1")
    if cancel:
        assert pd.abort(ticket, CANCEL, at_ns=3)
    sim.run()
    if cancel:
        with pytest.raises(KeyError):
            sim.copy_status("copy:1")
        assert pd.status(ticket) is HandoverStatus.ABORTED
        assert store.get(two.target_key).lifecycle is Lifecycle.TOMBSTONE
        assert sim.record.resource_bytes["ub"] == 3
    else:
        assert sim.FenceState("copy:1") == Completed(20)
        assert pd.acknowledge(acks[0])
        assert pd.status(ticket) is HandoverStatus.COMMITTED
        assert sim.record.resource_bytes["ub"] == 20
