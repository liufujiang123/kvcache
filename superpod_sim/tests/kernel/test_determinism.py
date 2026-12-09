from hashlib import sha256

import pytest

from superpod_sim.frozen.engine_api import CopyMode, CopyPlan, EventKey, Phase
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.simkernel.transfers import Leg, Route


def scenario(seed, shared):
    sim = SimKernel(seed=seed, config={"shared": shared})
    sim.add_slots("dma", 3)
    for name in ("shared", "isolated"):
        sim.add_bandwidth(name, 4 * 10**9)
    for endpoint, res in (("a", "shared"), ("b", "shared" if shared else "isolated")):
        sim.register_route(Route(endpoint, endpoint, endpoint, CopyMode.LOCAL,
                                 (Leg(((res,1),), (("dma",1),)),)))
    for i in range(12):
        endpoint = "ab"[i % 2]
        size = sim.random.randrange(1, 70)
        sim.schedule(sim.random.randrange(10), Phase.ADMISSION, lambda p=endpoint, s=size:
            sim.CopyAsync(CopyPlan(p, p, s, 0, (), p, CopyMode.LOCAL)))
    sim.run()
    assert_byte_conservation(sim)
    return sim


@pytest.mark.parametrize("seed", [7, 23, 43])
@pytest.mark.parametrize("shared", [False, True])
def test_same_seed_same_log_and_strict_event_keys(seed, shared):
    one, two = scenario(seed, shared), scenario(seed, shared)
    data = one.record.events_bytes()
    assert data == two.record.events_bytes()
    assert one.record.events_hash() == two.record.events_hash() == sha256(data).hexdigest()
    keys = [EventKey(row["tick_ns"], Phase(row["phase"]), row["seq"])
            for row in one.record.events if row["event"] == "dispatch"]
    assert len(keys) == len(set(keys)) == one.events_executed
    assert keys == sorted(keys)
