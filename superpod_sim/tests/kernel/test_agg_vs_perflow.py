import pytest

from superpod_sim.frozen.engine_api import CopyMode, CopyPlan, Phase
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.simkernel.transfers import Leg, Route


def run(seed, batch):
    sim = SimKernel(seed=seed, batch_launches=batch)
    for name in "xyz":
        sim.add_bandwidth(name, 3 * 10**9)
    for label, path in (("a", (("x",1),("y",2))), ("b", (("x",1),)), ("c", (("z",1),))):
        sim.register_route(Route(label, label, label, CopyMode.LOCAL, (Leg(path),)))
    handles = []
    for i in range(30):
        endpoint = "abc"[i % 3]
        plan = CopyPlan(endpoint, endpoint, sim.random.randrange(1, 30), i % 4, (),
                        endpoint, CopyMode.LOCAL)
        sim.schedule(sim.random.randrange(4), Phase.ADMISSION,
                     lambda plan=plan: handles.append(sim.CopyAsync(plan)))
    sim.run()
    assert_byte_conservation(sim)
    return ([sim.FenceState(h) for h in handles], dict(sim.record.resource_bytes),
            sim.stream.recalculations)


@pytest.mark.parametrize("seed", [0, 7, 29])
def test_same_phase_exact_batch_matches_per_arrival_refill(seed):
    batched, ref = run(seed, True), run(seed, False)
    assert batched[:2] == ref[:2]  # Zero error in completion tick and byte debit.
    assert batched[2] < ref[2]
