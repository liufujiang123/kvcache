import pytest

from superpod_sim.frozen.engine_api import Completed, CopyMode, CopyPlan, Pending, Phase
from superpod_sim.simkernel.invariants import GenerationGuard, assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.simkernel.transfers import Leg, Route


MODE = CopyMode.REGISTERED_ASYNC


def setup_direct(*, complete_ns=None):
    sim = SimKernel()
    sim.add_bandwidth("ub", 10**9)
    sim.add_slots("dma", 1)
    if complete_ns is not None:
        sim.add_slots("completion", 1)
    sim.register_route(Route("route", "a", "b", MODE,
        (Leg((("ub",1),), (("dma",1),)),),
        complete_pool="completion" if complete_ns is not None else None,
        complete_ns=complete_ns or 0))
    return sim, CopyPlan("a", "b", 10, 0, ("cancel",), "route", MODE)


def test_core_limit_cpu_cost_and_no_phase_rewind():
    sim = SimKernel(strategy_cost_ns=7)
    sim.add_slots("cpu", 1)
    done = []
    sim.cpu_task("cpu", 11, request="r", on_complete=lambda t: done.append(("cpu", t)))
    sim.call_policy("cpu", lambda: "decision", request="r",
                    on_complete=lambda t, x: done.append((x, t)))
    sim.run()
    assert done == [("cpu", 11), ("decision", 18)]
    assert sim.record.cpu_ns_by_kind == {"cpu": 11, "policy": 7}
    assert any(r["stage"] == "policy" and r["wait_ns"] == 11 for r in sim.record.requests["r"])
    with pytest.raises(ValueError, match="rewind"):
        sim.schedule(18, Phase.COMPLETE_RELEASE, lambda: None)
    assert sim.device_op("no-op") is None
    sim.device_op("issued", claims=(("cpu",1),), on_complete=lambda t: done.append(("issued",t)))
    sim.run()
    assert done[-1] == ("issued",20)


def test_copy_authorization_dependencies_desc_and_pinning():
    sim, plan = setup_direct()
    with pytest.raises(ValueError, match="fabric token"):
        sim.CopyAsync(CopyPlan("a", "b", 1, 0, (), None, MODE))
    with pytest.raises(ValueError, match="fabric token"):
        sim.CopyAsync(CopyPlan("a", "b", 1, 0, (), "route", CopyMode.MAPPED_REMOTE))
    sim.add_memory("hbm", 32, reserved_bytes=3)
    a = sim.Alloc("hbm", 16, 8)
    assert sim.resources.allocations[a].offset == 8
    assert sim.resources.slots["dma"].used == 0
    with pytest.raises(MemoryError):
        sim.Alloc("hbm", 33, 1)
    p = sim.CopyAsync(plan)
    h = sim.CopyAsync(plan)
    sim.protect_copy_buffers(h, (a,))
    sim.bind_copy_dependencies(h, (p,))
    with pytest.raises(ValueError, match="pinned"):
        sim.Free(a)
    with pytest.raises(AssertionError, match="successful"):
        sim.Publish(h)
    sim.run(9)
    assert sim.FenceState(h) == sim.FenceState(p) == Pending()
    sim.run()
    assert sim.FenceState(h) == Completed(20)
    sim.Publish(h)
    sim.Free(a)
    sim.resources.validate()
    assert_byte_conservation(sim)


def test_fault_pause_recovery_and_cancel_skip_stale_time():
    sim, plan = setup_direct()
    h = sim.CopyAsync(plan)
    sim.schedule(3, Phase.COMPLETE_RELEASE, lambda: sim.set_bandwidth_available("ub", False))
    sim.run(5)
    assert sim.FenceState(h) == Pending()
    with pytest.raises(ValueError, match="unavailable"):
        sim.CopyAsync(plan)
    assert sim.record.resource_bytes["ub"] == 3
    sim.schedule(10, Phase.COMPLETE_RELEASE, lambda: sim.set_bandwidth_available("ub", True))
    sim.run()
    assert sim.FenceState(h) == Completed(17)
    assert sim.events_skipped >= 1
    h = sim.CopyAsync(plan)
    sim.run(20)  # Submission after COMPLETE at t17 starts at t17.
    assert not sim.cancel_copy(h, "unknown_trigger")
    assert sim.cancel_copy(h, "cancel")
    sim.run()
    assert sim.now_ns == 20  # No event at this tick was dispatched before the explicit horizon.
    assert sim.copy_status(h) == "cancelled" and sim.FenceState(h) == Pending()
    assert_byte_conservation(sim)


@pytest.mark.parametrize("feedback_ns,target",[ (None,10), (3,13) ])
def test_completion_wins_cancellation_at_actual_fence_tick(feedback_ns, target):
    sim, plan = setup_direct(complete_ns=feedback_ns)
    h = sim.CopyAsync(plan)
    received = []
    sim.OnComplete(h, received.append)
    # Cancellation is enqueued before the copy even reaches LAUNCH, so its
    # event sequence is earlier than the eventual wire/receipt completion.
    assert sim.cancel_copy(h, "cancel", at_ns=target)
    sim.run()
    assert received == [target] and sim.FenceState(h) == Completed(target)
    sim.OnComplete(h, received.append)  # Late observers still get the actual tick.
    assert received == [target, target]
    sim.Publish(h)
    assert_byte_conservation(sim)


def staged():
    sim = SimKernel()
    sim.add_memory("numa0:ddr_stage", 20)
    sim.add_slots("dma", 1)
    sim.add_slots("cpu", 1)
    for res in ("src_rd", "numa0_wr", "numa0_rd", "dst_wr"):
        sim.add_bandwidth(res, 10**9, kind="memory")
    sim.register_route(Route("stage", "a", "b", CopyMode.STAGED, (
        Leg((("src_rd",1),("numa0_wr",1)), (("dma",1),), 1),
        Leg((("numa0_rd",1),("dst_wr",1)), (("dma",1),), 1),
    ), "numa0:ddr_stage", "cpu", 2, "cpu", 3))
    h = sim.CopyAsync(CopyPlan("a", "b", 20, 0, ("cancel",), "stage", CopyMode.STAGED))
    return sim, h


def test_staged_copy_two_legs_clock_and_ddr_read_write():
    sim, h = staged()
    sim.run(24)
    assert sim.resources.memory["numa0:ddr_stage"].used == 20
    assert sim.FenceState(h) == Pending()
    sim.run()
    assert sim.FenceState(h) == Completed(47)
    assert sim.record.cpu_ns_by_kind == {"copy_submit": 2, "copy_complete": 3}
    assert sim.record.resource_bytes == {r: 20 for r in ("src_rd","numa0_wr","numa0_rd","dst_wr")}
    assert sim.resources.memory["numa0:ddr_stage"].used == 0
    assert_byte_conservation(sim)


@pytest.mark.parametrize("stop,expected", [(12, {"src_rd": 9,"numa0_wr": 9}),
                                           (23, {"src_rd": 20,"numa0_wr": 20}),
                                           (28, {"src_rd": 20,"numa0_wr": 20,
                                                 "numa0_rd": 4,"dst_wr": 4})])
def test_cancel_staged_partial_no_success_no_scratch_leak(stop, expected):
    sim, h = staged()
    success, terminal = [], []
    sim.OnComplete(h, success.append)
    sim.when_copy_terminal(h, lambda *args: terminal.append(args))
    assert sim.cancel_copy(h, "cancel", at_ns=stop)
    sim.run()
    assert success == [] and terminal == [("cancelled",stop)] and sim.FenceState(h) == Pending()
    assert sim.record.resource_bytes == expected
    assert sim.resources.memory["numa0:ddr_stage"].used == sim.resources.slots["dma"].used == 0
    assert_byte_conservation(sim)


def test_cancel_keeps_already_issued_completion_cpu_charge():
    sim, plan = setup_direct(complete_ns=5)
    h = sim.CopyAsync(plan)
    sim.schedule(12, Phase.COMPLETE_RELEASE, lambda: sim.cancel_copy(h, "cancel"))
    sim.run()
    assert sim.copy_status(h) == "cancelled" and sim.FenceState(h) == Pending()
    assert sim.record.cpu_ns_by_kind["copy_complete"] == 5 and sim.now_ns == 15
    assert sim.record.resource_bytes["ub"] == 10


def test_generation_and_unready_decode_guard():
    sim, plan = setup_direct()
    h = sim.CopyAsync(plan)
    sim.device_op("decode", compute_ns=1, ready_copies=(h,))
    with pytest.raises(AssertionError, match="decode"):
        sim.run()
    sim.run()
    sim.Publish(h)
    sim.device_op("decode", compute_ns=1, ready_copies=(h,))
    sim.run()
    identity = GenerationGuard()
    identity.advance("state", 1)
    identity.advance("state", 3)
    assert not identity.matches("state", 1)
    with pytest.raises(ValueError):
        identity.tombstone("state", 1)
    identity.tombstone("state", 3)
    assert not identity.matches("state", 3)
    with pytest.raises(ValueError):
        identity.advance("state", 4)



def test_cancel_requested_after_completion_phase_defers_to_next_tick():
    sim, plan = setup_direct()
    handle = sim.CopyAsync(plan)
    sim.schedule(1, Phase.LAUNCH, lambda: sim.cancel_copy(handle, "cancel"))
    sim.run()
    assert sim.now_ns == 2
    assert sim.copy_status(handle) == "cancelled"
    assert sim.record.resource_bytes["ub"] == 2
    assert_byte_conservation(sim)


def test_dma_descriptor_shortage_queues_without_blocking_capacity():
    sim, plan = setup_direct()
    sim.add_memory("dest", 8)
    a, b = sim.CopyAsync(plan), sim.CopyAsync(plan)
    sim.run(5)
    assert sim.resources.slots["dma"].used == sim.resources.slots["dma"].queued == 1
    block = sim.Alloc("dest", 8, 1)
    assert sim.resources.allocations[block].size == 8
    sim.run()
    assert [sim.FenceState(h) for h in (a,b)] == [Completed(10),Completed(20)]
    assert next(r for r in sim.record.requests[b] if r["stage"]=="copy_leg:0")["wait_ns"] == 10
