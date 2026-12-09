from dataclasses import fields

from superpod_sim.frozen.engine_api import CopyMode, CopyPlan, ReadyBundle
from superpod_sim.policies.contracts import (
    Grant, LocalReadyEntry, RouteInfo, TransferEntry, TransferPlan,
)
from superpod_sim.policies.gateway import (
    Code, CopyIntent, FabricIssuer, LocalRecord, ProposalBroker, Scope,
    global_ready, local_ready, transfer_batch,
)
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.topology.generator import build_topology


def test_local_ready_scope_prefix_generation_and_tier():
    key = ("model-v1", "layout-v1", "prefix-id")
    good = LocalRecord(LocalReadyEntry("good", 48), "t", "i", True, key, 7, "numa0")
    rows = (good,
            LocalRecord(LocalReadyEntry("same_length_other_prefix", 48), "t", "i", True,
                        (*key[:2], "different"), 7, "numa0"),
            LocalRecord(LocalReadyEntry("other_tenant", 48), "other", "i", True, key, 7, "numa0"),
            LocalRecord(LocalReadyEntry("other_instance", 48), "t", "other", True, key, 7, "numa0"),
            LocalRecord(LocalReadyEntry("writing", 48), "t", "i", False, key, 7, "numa0"),
            LocalRecord(LocalReadyEntry("old_generation", 48), "t", "i", True, key, 6, "numa0"),
            LocalRecord(LocalReadyEntry("other_locality", 48), "t", "i", True, key, 7, "numa1"))
    ctx = dict(sharing_domain="t", instance="i", input_tokens=50, compat_key=key, generation=7, locality_domain="numa0")
    assert local_ready("L0_bare", rows, **ctx) == ()
    assert local_ready("L1_state", rows, **ctx) == (good.entry,)
    bundles = (ReadyBundle("global", 48),)
    assert global_ready("L1_state", "reuse", bundles, input_tokens=50) == ()
    assert global_ready("L3_full", "placement", bundles, input_tokens=50) == ()
    assert global_ready("L3_full", "reuse", bundles, input_tokens=50) == bundles


def test_route_info_follows_fabric_binding_live_direction_and_no_ranking():
    sim = SimKernel()
    fabric = FabricIssuer(sim, build_topology("lab-4"))
    mode = CopyMode.REGISTERED_ASYNC
    t1 = fabric.install("npu0", "npu3", mode, registered=True, plane="ub1")
    t2 = fabric.install("npu0", "npu3", mode, registered=True, plane="ub0")
    assert fabric.project("L1_state", (t1, t2)) == ()
    assert tuple(f.name for f in fields(RouteInfo)) == (
        "route_token", "plane", "direction", "conservative_bw")
    assert [(r.route_token, r.plane, r.direction) for r in fabric.project(
        "L2_traffic", (t1, "unauthorized", t2))] == [(t1, "ub1", "out"), (t2, "ub0", "out")]
    sim.set_bandwidth_available("ub:ub1:npu0:in", False)
    sim.run()
    assert [r.route_token for r in fabric.project("L2_traffic", (t1, t2))] == [t2]


def test_proposal_conflict_stale_one_shot_and_failed_cpu_charge():
    s = SimKernel()
    s.add_slots("cpu", 1)
    b = ProposalBroker(s, "cpu", policy_cost_ns=109)
    scope = Scope(states=frozenset({"x"}), routes=frozenset({"a", "b"}),
                  state_route_pairs=frozenset({("x", "a"), ("x", "b")}))
    x = b.issue(2, scope, action="place")
    conflict = TransferPlan((TransferEntry("x", "a"), TransferEntry("x", "b")))
    assert b.consume(x, 2, conflict, action="place").code is Code.CONFLICT
    assert b.consume(x, 2, conflict, action="place").code is Code.STALE
    y = b.issue(2, scope, action="allocate")
    assert b.consume(y, 3, Grant(), action="allocate").code is Code.STALE
    out = []
    b.invoke(action="allocate", scope=Scope(), generation=lambda: 4, decide=Grant,
             revalidate=lambda _: False, apply=lambda r, _: out.append(r))
    s.run()
    assert out[0].code is Code.TEMPORARILY_UNAVAILABLE
    assert out[0].retry_on_state_event
    assert s.record.cpu_ns_by_kind["policy"] == 109


def test_invalid_member_rejects_entire_transfer_batch_before_any_copy():
    s = SimKernel()
    f = FabricIssuer(s, build_topology("lab-4"))
    mode = CopyMode.REGISTERED_ASYNC
    token = f.install("npu0", "npu2", mode, registered=True)
    ok = CopyIntent(CopyPlan("npu0", "npu2", 1024, 0, (), token, mode))
    bad = CopyIntent(CopyPlan("npu0", "npu2", 1024, 0, (), "not-issued", mode))
    out = []
    assert transfer_batch(s, (ok, bad), finish=lambda *x: out.append(x)) == ()
    assert out == [(False, ())]
    assert not s.transfers.copies
    handles = transfer_batch(s, (ok, ok), finish=lambda *x: out.append(x))
    assert len(handles) == 2
    s.run()
    assert out[-1] == (True, handles)
    events = [r["event"] for r in s.record.events if r.get("copy") in handles]
    assert events.index("publish") > max(i for i, name in enumerate(events) if name == "fence")


def test_cross_proposal_conflicts_in_same_tick_do_not_admit_both():
    sim = SimKernel()
    sim.add_slots("policy", 1)
    b = ProposalBroker(sim, "policy")
    scope = Scope(states=frozenset({"x"}), routes=frozenset({"y"}))
    p = TransferPlan((TransferEntry("x", "y"),))
    a, c = b.issue(0, scope, action="place"), b.issue(0, scope, action="place")
    assert b.consume(a, 0, p, action="place").code is Code.ACCEPTED
    assert b.consume(c, 0, p, action="place").code is Code.CONFLICT
    sim.run(1)
    assert b.consume(b.issue(0, scope, action="place"), 0, p, action="place").code is Code.ACCEPTED


def test_global_view_filters_the_index_itself_and_will_not_issue_to_placement():
    from pytest import raises

    from superpod_sim.frozen.views import PrefixStatus
    from superpod_sim.policies.gateway import policy_view

    sim = SimKernel()
    scopes = {"ready_prefixes": (PrefixStatus("present", "here", True),
                                 PrefixStatus("hidden", "there", True),
                                 PrefixStatus("writing", "here", False))}
    with raises(PermissionError, match="exclusive"):
        policy_view(sim, "L3_full", role="placement", scopes=scopes)
    assert not hasattr(policy_view(sim, "L1_state", role="reuse", scopes=scopes),
                       "global_prefix_index")
    allowed = (ReadyBundle("present", 32), ReadyBundle("writing", 32))
    view = policy_view(sim, "L3_full", role="reuse", scopes=scopes, allowed_global_bundles=allowed)
    assert view.global_prefix_index.value == (PrefixStatus("present", "here", True),)


def test_late_physical_failure_keeps_wire_bytes_without_partial_publication():
    from superpod_sim.simkernel.transfers import Leg, Route

    sim = SimKernel()
    sim.add_bandwidth("link", 10**9)
    sim.add_slots("dma", 1, queue_depth=0)
    mode = CopyMode.REGISTERED_ASYNC
    route = Route("issued", "src", "dst", mode, (Leg((("link", 1),), (("dma", 1),)),))
    sim.register_route(route)
    intent = CopyIntent(CopyPlan("src", "dst", 4096, 0, (), "issued", mode))
    finished = []
    handles = transfer_batch(sim, (intent, intent), finish=lambda *x: finished.append(x))
    sim.run()
    assert [sim.copy_status(h) for h in handles] == ["completed", "failed"]
    assert finished == [(False, handles)] and sim.record.resource_bytes["link"] == 4096
    assert not any(e["event"] == "publish" for e in sim.record.events)


def test_receipt_cannot_be_rebound_to_a_different_action():
    broker = ProposalBroker(SimKernel(), "cpu")
    ticket = broker.issue(18, Scope(), action="allocate")
    assert broker.consume(ticket, 18, TransferPlan(), action="place").code is Code.OUT_OF_SCOPE
    assert broker.consume(ticket, 18, Grant(), action="allocate").code is Code.STALE
