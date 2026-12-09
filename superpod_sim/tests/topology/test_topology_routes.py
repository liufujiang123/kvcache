import pytest

from superpod_sim.frozen.engine_api import CopyMode
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.topology.asserts import TopologyError
from superpod_sim.topology.generator import build_topology


def test_registered_direct_route_hydrates_only_touched_graph():
    g, k = build_topology("atlas950-1024-modelarts"), SimKernel()
    assert not k.resources.bandwidth and not k.resources.memory
    route = g.install_route(k, "npu0", "npu64", CopyMode.REGISTERED_ASYNC, plane="ub3", registered=True)
    demanded = dict(route.legs[0].demand)
    assert len(k.resources.bandwidth) < 30
    uplinks = [g.ports[p] for p in demanded if p in g.ports]
    assert len(uplinks) == 2
    assert uplinks[0].destination == uplinks[1].source
    assert {uplinks[0].source_rack, uplinks[1].destination_rack} == {0, 1}
    assert {x.plane for x in uplinks} == {"ub3"}
    assert k.resources.bandwidth[uplinks[0].name].capacity_Bps == 70 * 10**9
    assert route.submit_ns == route.complete_ns == 5000
    assert g.install_route(k, "npu0", "npu64", CopyMode.REGISTERED_ASYNC,
                           plane="ub3", registered=True) is route
    reverse = g.install_route(k, "npu64", "npu0", CopyMode.REGISTERED_ASYNC, plane="ub3", registered=True)
    assert {p.reverse for p in uplinks} <= set(dict(reverse.legs[0].demand))


def test_access_permissions_staging_numa_and_shared_hbm_coefficients():
    g, k = build_topology(), SimKernel()
    with pytest.raises(TopologyError, match="registration"):
        g.install_route(k, "npu0", "npu1", CopyMode.REGISTERED_ASYNC)
    for mode in (CopyMode.DEVICE_INITIATED, CopyMode.MAPPED_REMOTE):
        with pytest.raises(TopologyError, match="unavailable"):
            g.install_route(k, "npu0", "npu1", mode, registered=True, mapped=True)
    with pytest.raises(TopologyError, match="remote DDR"):
        g.install_route(k, "npu0", "numa1", CopyMode.REGISTERED_ASYNC, registered=True)
    with pytest.raises(TopologyError, match="local permission"):
        g.install_route(k, "npu0", "npu1", CopyMode.LOCAL)
    with pytest.raises(TopologyError, match="two devices"):
        g.install_route(k, "numa0", "npu2", CopyMode.STAGED)
    with pytest.raises(TopologyError, match="local to both"):
        g.install_route(k, "npu0", "npu2", CopyMode.STAGED, staging_numa="npu1")
    staged = g.install_route(k, "npu0", "npu2", CopyMode.STAGED)
    assert staged.staging_pool == "staging:numa0"
    stage = k.resources.memory[staged.staging_pool].capacity
    assert k.resources.memory["numa0"].reserved == stage
    assert "ddr:numa0:write" in dict(staged.legs[0].demand)
    assert {"ddr:numa0:read", "numa-bridge:numa0:numa1"} <= set(dict(staged.legs[1].demand))
    local = g.install_route(k, "npu0", "npu0", CopyMode.LOCAL)
    assert dict(local.legs[0].demand)["hbm:npu0:shared"] == 2


def test_generic_gpu_host_path_and_cross_superpod_ethernet():
    gpu, k = build_topology("gpu-reference"), SimKernel()
    gpu_local = gpu.install_route(k, "gpu0", "numa0", CopyMode.LOCAL)
    assert "pcie:gpu0:d2h" in dict(gpu_local.legs[0].demand)
    other = gpu.install_route(k, "gpu0", "gpu1", CopyMode.REGISTERED_ASYNC, registered=True)
    assert "nvlink:nv0:gpu0:in" in dict(other.legs[0].demand)
    pod, k = build_topology("multi-superpod"), SimKernel()
    cross = pod.install_route(k, "npu0", "npu64", CopyMode.REGISTERED_ASYNC, registered=True)
    assert {"roce-cut:pod0:up", "roce-cut:pod1:down"} <= set(dict(cross.legs[0].demand))
    with pytest.raises(TopologyError, match="RoCE"):
        pod.install_route(k, "npu0", "npu64", CopyMode.REGISTERED_ASYNC, plane="ub0", registered=True)


def test_numa_worker_capacity_and_compute_time_are_separate_from_byte_counters():
    top, k = build_topology("lab-4"), SimKernel()
    names = top.install_compute(k, "numa0")
    assert set(names) == {"scheduler", "submit", "completion", "general"}
    assert sum(k.resources.slots[name].count for name in names.values()) == 8
    top.install_compute(k, "npu0")
    assert top.compute_duration_ns("npu0", cube_flops=180_000_000, vector_flops=12_000_000) == 2000
    assert top.compute_duration_ns("npu0", cube_flops=180_000_000, vector_flops=12_000_000,
                                   overlap=True) == 1000
    assert "npu0:cube" not in k.resources.bandwidth
