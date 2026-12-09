from dataclasses import FrozenInstanceError, dataclass, fields

import pytest

from superpod_sim.frozen import engine_api as api
from superpod_sim.frozen import views as v
from superpod_sim.runtime.authorization import PolicyArgumentIssuer, authorize_copy_route
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.topology.generator import build_topology


class Probe:
    def allocate(self, demand, views):
        self.allocation = (demand, views)
        return api.Grant()

    def place(self, states, deadlines, routes, views):
        self.placement = (states, deadlines, routes, views)
        return api.TransferPlan()

    def select_prefix(self, request, ready_bundles, routes, views):
        self.prefix = (request, ready_bundles, routes, views)
        return api.RestorePlan()


@pytest.fixture
def lab():
    topology, sim = build_topology("lab-4"), SimKernel()
    route = topology.install_route(sim, "npu0", "npu1", api.CopyMode.REGISTERED_ASYNC, registered=True)
    sim.run(until_ns=10)
    return sim, route


@pytest.mark.parametrize(("tier", "view_cls", "traffic", "prefix"), [
    ("L0_bare", v.L0Bare, False, False),
    ("L1_state", v.L1State, False, False),
    ("L2_traffic", v.L2Traffic, True, False),
    ("L3_full", v.L3Full, True, True),
])
def test_every_plugin_argument_has_the_exact_scope_and_type(lab, tier, view_cls, traffic, prefix):
    sim, route = lab
    probe = Probe()
    ready = api.ReadyBundle("ready", 8)
    future = api.ReadyBundle("writing-not-yet-ready", 16)
    ready_reads = []

    def ready_for(request):
        ready_reads.append(request)
        return (ready,)

    issuer = PolicyArgumentIssuer(sim, tier, ready_for=ready_for)
    view_scope = {"pools": ("npu0",), "window_ns": 5, "generation": 2,
                  "state": (v.StateOccupancy("full", 0),),
                  "numa": (v.NUMAOwnership("npu0", "numa0"),),
                  "ready_prefixes": (v.PrefixStatus("ready", "npu0", True),)}
    demand = api.AllocationDemand(api.MemoryKind("npu0"), 4096, 4096)
    assert type(issuer.allocate(probe, demand, view_scopes=view_scope)) is api.Grant
    assert not sim.resources.allocations  # Nominal plans must not mutate the ledger.
    assert probe.allocation[0] == demand and probe.allocation[0] is not demand

    state = api.StateCandidate("scoped")
    deadline = api.StateDeadline("scoped", 123)  # Known at admission, not a future event.
    tokens = (route.token, "not-installed", route.token)
    assert type(issuer.place(probe, (state,), deadlines=(api.StateDeadline("unscoped", 100), deadline),
                             route_tokens=tokens, view_scopes=view_scope)) is api.TransferPlan
    states, deadlines, routes, place_view = probe.placement
    assert states == (state,) and states[0] is not state
    assert deadlines == ((deadline,) if traffic else ())
    assert routes == ((api.RouteCandidate(route.token),) if traffic else ())
    assert not sim.transfers.copies

    arrived = api.ArrivedRequest("arrived", 10, 16)
    assert type(issuer.select_prefix(probe, arrived, ready_bundles=(future, ready), route_tokens=tokens,
                                     view_scopes=view_scope)) is api.RestorePlan
    request, bundles, prefix_routes, prefix_view = probe.prefix
    assert request == arrived and request is not arrived
    assert tuple(f.name for f in fields(request)) == ("request_id", "arrival_ns", "input_tokens")
    assert prefix_routes == routes
    assert bundles == ((ready,) if prefix else ())
    assert ready_reads == ([arrived] if prefix else [])
    for snapshot in (probe.allocation[-1], place_view, prefix_view):
        assert type(snapshot) is view_cls
        assert snapshot.generation == 2
        assert all(getattr(snapshot, f.name).window == v.Window(5, 10)
                   for f in fields(snapshot) if f.name != "generation")
        assert hasattr(snapshot, "numa_ownership") is traffic
        assert hasattr(snapshot, "global_prefix_index") is prefix
    with pytest.raises(FrozenInstanceError):
        request.input_tokens = 999
    if routes:
        assert tuple(f.name for f in fields(routes[0])) == ("route_token",)
        with pytest.raises(FrozenInstanceError):
            routes[0].route_token = "different"


def test_future_request_richer_shapes_and_mutable_leaves_are_rejected(lab):
    sim, route = lab
    probe = Probe()
    issuer = PolicyArgumentIssuer(sim, "L3_full")

    @dataclass(frozen=True, slots=True)
    class TraceShapedRequest(api.ArrivedRequest):
        output_tokens: int

    with pytest.raises(ValueError, match="not arrived"):
        issuer.select_prefix(probe, api.ArrivedRequest("future", sim.now_ns + 1, 16))
    with pytest.raises(TypeError, match="exactly ArrivedRequest"):
        issuer.select_prefix(probe, TraceShapedRequest("r", 9, 16, 111))
    with pytest.raises(TypeError, match="invalid scalar"):
        issuer.select_prefix(probe, api.ArrivedRequest(["mutable"], 9, 16))
    with pytest.raises(ValueError, match="current request-scoped readiness"):
        issuer.select_prefix(probe, api.ArrivedRequest("r", 9, 16), ready_bundles=(api.ReadyBundle("f", 1),))
    with pytest.raises(TypeError, match="opaque fabric handles"):
        issuer.place(probe, (), route_tokens=(route,))
    with pytest.raises(TypeError, match="invalid scalar"):
        issuer.place(probe, (), view_scopes={"state": (v.StateOccupancy("full", [1]),)})
    with pytest.raises(ValueError, match="unknown policy view scope"):
        issuer.place(probe, (), view_scopes={"future_output_tokens": (1, 2)})
    assert not vars(probe)  # None of the rejected inputs were given to the policy.


def test_live_registered_route_check_is_read_only_and_recovers_after_outage(lab):
    sim, route = lab
    args = dict(route_token=route.token, src=route.src, dst=route.dst, mode=route.mode)
    assert authorize_copy_route(sim, **args).allowed
    deny = authorize_copy_route(sim, **(args | {"dst": route.src}))
    assert not deny.allowed and deny.reason == "endpoint_or_mode_mismatch"
    deny = authorize_copy_route(sim, **(args | {"route_token": "missing"}))
    assert not deny.allowed and deny.reason == "unknown_route"

    probe = Probe()
    issuer = PolicyArgumentIssuer(sim, "L2_traffic")
    resource, _ = route.legs[0].demand[0]
    sim.set_bandwidth_available(resource, False)
    sim.run()
    assert authorize_copy_route(sim, **args).reason == "route_unavailable"
    issuer.place(probe, (), route_tokens=(route.token,))
    assert probe.placement[2] == ()
    sim.set_bandwidth_available(resource, True)
    sim.run()
    issuer.place(probe, (), route_tokens=(route.token,))
    assert probe.placement[2] == (api.RouteCandidate(route.token),)
    assert not sim.transfers.copies


def test_issuer_projects_at_the_charged_policy_decision_tick(lab):
    sim, _ = lab
    sim.add_slots("test-scheduler", 1)
    probe = Probe()
    issuer = PolicyArgumentIssuer(sim, "L1_state")
    sim.call_policy("test-scheduler", lambda: issuer.select_prefix(probe, api.ArrivedRequest("r", 10, 20)),
                    cost_ns=13, request="r")
    sim.run()
    assert sim.record.cpu_ns_by_kind["policy"] == 13
    assert probe.prefix[-1].occupied_bytes.window.end_ns == 23


def test_bundle_follows_current_truthstate_and_request_scope(lab):
    from superpod_sim.truthstate.store import StateKey, TruthState

    sim, _ = lab
    store = TruthState()
    key = StateKey("model", "layout", "domain", "prefix/8", "prefix", "shard", 1, "npu0")
    store.reserve(key, "current-owner")
    store.begin_write(key)
    candidate = api.ReadyBundle("bundle", 8)

    def ready_for(request):
        if request.request_id != "member":
            return ()
        state = store.get(key)
        return (candidate,) if (state.lifecycle, state.owner) == (api.Lifecycle.READY, "current-owner") else ()

    issuer = PolicyArgumentIssuer(sim, "L3_full", ready_for=ready_for)
    probe = Probe()

    def visible(request_id):
        issuer.select_prefix(probe, api.ArrivedRequest(request_id, 10, 8), ready_bundles=(candidate,))
        return probe.prefix[1]

    assert visible("member") == ()
    store.complete_write(key)
    assert visible("member") == (candidate,)
    assert visible("nonmember") == ()
    store.tombstone(key)
    assert visible("member") == ()
