from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from superpod_sim.frozen.engine_api import Completed, CopyMode, CopyPlan, Phase
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.simkernel.stream_model import weighted_max_min
from superpod_sim.simkernel.transfers import Leg, Route


FIXTURES = sorted(Path(__file__).parents[1].joinpath("golden").glob("*.yaml"))


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_real_engine_matches_analytic_goldens(fixture):
    case = yaml.safe_load(fixture.read_text())
    sim = SimKernel(config={"case": case["id"]})
    for name, capacity in case["capacities_Bps"].items():
        sim.add_bandwidth(name, capacity)
    handles = {}
    for flow in case["flows"]:
        name = flow["id"]
        sim.register_route(Route(name, name, name, CopyMode.LOCAL, (
            Leg(tuple((res, 1) for res in flow["path"]), startup_ns=case["startup_ns"]),
        )))
        def submit(f=flow):
            name = f["id"]
            handles[name] = sim.CopyAsync(CopyPlan(name, name, f["bytes"], f["weight"] - 1,
                                                 (), name, CopyMode.LOCAL))
        sim.schedule(flow["start_ns"], Phase.ADMISSION, submit)
    sim.run()
    for name, h in handles.items():
        assert sim.FenceState(h) == Completed(case["expected_completion_ns"][name])
    assert sim.record.resource_bytes == case["expected_bytes_by_resource"]
    assert_byte_conservation(sim)


def test_lexicographic_solver_with_resource_coefficients_and_weights():
    caps = {"shared": 24, "destination": 30}
    demand = {"a": (("shared",1),), "b": (("shared",2),("destination",1)),
              "c": (("destination",1),)}
    assert weighted_max_min(caps, demand, {"a": 2, "b": 1, "c": 1}) == {"a": 12, "b": 6, "c": 24}
    assert weighted_max_min({"r": 1}, {f:(("r",1),) for f in "ab"}, {"a": 2, "b": 1}) == {
        "a": Fraction(2,3), "b": Fraction(1,3),
    }



def test_lexicographic_bottleneck_certificate_and_order_independence():
    from random import Random
    rng = Random(407)
    for _ in range(60):
        caps = {f"r{i}": rng.randrange(1,100) for i in range(4)}
        demand = {f"f{i}": tuple((r,rng.randrange(1,5)) for r in rng.sample(tuple(caps),rng.randrange(1,5)))
                  for i in range(6)}
        weights = {f:rng.randrange(1,6) for f in demand}
        allocation = weighted_max_min(caps,demand,weights)
        usage = {r:sum(dict(path).get(r,0)*allocation[f] for f,path in demand.items()) for r in caps}
        assert all(0 < allocation[f] for f in demand)
        assert all(usage[r] <= cap for r,cap in caps.items())
        # Increasing any flow requires hurting an equal/lower normalized
        # share on at least one of its saturated constraints.
        for f,path in demand.items():
            assert any(usage[r] == caps[r] and all(
                allocation[g]*weights[f] <= allocation[f]*weights[g]
                for g, other_path in demand.items() if r in dict(other_path)
            ) for r,_ in path)
        assert allocation == weighted_max_min(dict(reversed(tuple(caps.items()))),
                      {f:tuple(reversed(path)) for f,path in reversed(tuple(demand.items()))},weights)
