import pytest

from superpod_sim.frozen import views
from superpod_sim.frozen.engine_api import Completed, CopyMode, CopyPlan
from superpod_sim.simkernel import collective
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.simkernel.transfers import Leg, Route


@pytest.mark.parametrize("shared",[False,True])
def test_operator_memory_dma_parallel_planes_and_hbm_sharing(shared):
    sim = SimKernel(keep_events=False)
    for res in ("hbm","other_hbm","ub0","ub1"):
        sim.add_bandwidth(res, 10**9, kind="hbm" if "hbm" in res else "link",
                          direction="read", plane=res if "ub" in res else None)
    ends = []
    sim.device_op("decode", compute_ns=2, memory_bytes=20, demand=(("hbm",1),),
                  on_complete=ends.append)
    handles = []
    for ub, mem in (("ub0","hbm"), ("ub1","hbm" if shared else "other_hbm")):
        sim.register_route(Route(ub, ub, ub, CopyMode.LOCAL, (Leg(((ub,1),(mem,1))),)))
        handles.append(sim.CopyAsync(CopyPlan(ub, ub, 20, 0, (), ub, CopyMode.LOCAL)))
    sim.run(10)
    view = sim.view("L2_traffic", generation=1, window_ns=10, traffic_resources=("ub0","hbm"),
                    hbm_devices=(("hbm","npu0"),))
    assert type(view) is views.L2Traffic and view.generation == 1
    assert view.hbm_contention.value == (views.HBMContention("npu0",1.,0.),)
    assert view.link_bandwidth.value[0].link_id == "ub0"
    scope = sim.view("L0_bare", generation=1, window_ns=10)
    assert type(scope) is views.L0Bare and scope.inflight_bytes.value == 0
    scoped = sim.view("L0_bare", generation=1, window_ns=10, inflight_resources=("ub0",))
    assert scoped.inflight_bytes.value == (17 if shared else 15)
    sim.run()
    assert ends == [60 if shared else 40]
    assert [sim.FenceState(h) for h in handles] == [
        Completed(60 if shared else 40), Completed(60 if shared else 20),
    ]


@pytest.mark.parametrize("kind,num_rounds,expected_bytes", [
    ("ep",2,30),("tp",4,44),
])
def test_collective_expands_rank_routes_round_dependencies(kind,num_rounds,expected_bytes):
    sim = SimKernel()
    ranks = ("r0","r1","r2")
    sim.add_bandwidth("shared", 10**9)
    for src in ranks:
        for dst in ranks:
            if src != dst:
                sim.register_route(Route(src+dst, src, dst, CopyMode.REGISTERED_ASYNC,
                                         (Leg((("shared",1),)),)))
    rounds = collective.all_to_all_rounds(ranks,5) if kind == "ep" else collective.all_reduce_rounds(ranks, 11)
    done = []
    collective.submit(sim, kind, rounds, lambda s,d:(s+d,CopyMode.REGISTERED_ASYNC), complete=done.append)
    sim.run()
    rows = [r for r in sim.record.events if r["event"]=="collective_edge"]
    assert len(rows) == 3 * num_rounds and set(r["round"] for r in rows) == set(range(num_rounds))
    assert sim.record.resource_bytes["shared"] == expected_bytes
    assert done[0] == sim.now_ns >= sim.record.resource_bytes["shared"]
    assert_byte_conservation(sim)
