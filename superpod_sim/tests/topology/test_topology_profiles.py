from copy import deepcopy

import pytest

from superpod_sim.frozen.engine_api import CopyMode
from superpod_sim.topology.asserts import TopologyError
from superpod_sim.topology.generator import build_topology, parse_root_info


@pytest.mark.parametrize("name,devices,hosts,numas,planes,external", [
    ("lab-4", 4, 1, 2, 2, 0),
    ("atlas950-64", 64, 8, 16, 1, 0),
    ("atlas950-1024-modelarts", 1024, 128, 256, 8, 4096),
    ("atlas950-1024-product", 1024, 128, 256, 1, 32),
    ("multi-superpod", 128, 16, 32, 1, 4),
    ("gpu-reference", 8, 1, 2, 1, 0),
])
def test_shape_and_host_affinity(name, devices, hosts, numas, planes, external):
    top = build_topology(name)
    assert len(top.endpoints) == devices + numas
    ranks = [e for e in top.endpoints.values() if e.rank is not None]
    assert len({e.node for e in ranks}) == hosts
    assert all(top.endpoints[e.numa].node == e.node for e in ranks)
    assert len(top.membership) == planes and len(top.ports) == external
    expected_modes = {CopyMode.LOCAL, CopyMode.REGISTERED_ASYNC, CopyMode.STAGED}
    assert set(top.capabilities) == set(CopyMode)
    assert {k for k, v in top.capabilities.items() if v} == expected_modes
    assert not top.profile.val("remote_ddr_access_enabled")
    assert not top.profile.val("nvme_backing_enabled")
    assert top.profile.val("cross_superpod_roce_enabled") == (name == "multi-superpod")


def test_1024_editions_do_not_share_wiring_or_effective_spec():
    top = build_topology("atlas950-1024-modelarts")
    product = build_topology("atlas950-1024-product")
    assert top.profile.val("interconnect_cabinet_count") == 2
    assert product.profile.val("interconnect_cabinet_count") == 4
    expected = top.ports["ub-uplink:rack9:plane3:pic2:spine1:lane1:up"]
    assert expected.source == "rack9.l1.blade1"
    assert expected.source_socket == "plane1.pic3.port4"
    assert expected.destination == "l2.plane3.spine1"
    assert expected.destination_socket == "row6.rack9"
    assert top.ports[expected.reverse].source_socket == expected.destination_socket
    assert top.cut_rate(9, "ub3", direction="out", spec=True) == 1_600 * 10**9
    assert top.cut_rate(9, "ub3", direction="in") == 1_120 * 10**9
    assert product.cut_rate(9, "ub0", direction="in") == 70 * 10**9
    with pytest.raises(TopologyError, match="unknown"):
        product.cut_rate(9, "ub0", spec=True)
    assert set(top.ports).isdisjoint(product.ports)
    assert all(p.equivalent for p in product.ports.values())


def test_local_wire_counts_independent_planes_and_directions():
    top = build_topology()
    local = tuple(p for plane, eps in top.membership.items()
                  for ep in eps for p in top.internal_port_pair(ep, plane))
    assert len({p.name for p in local}) == 16
    edge, reverse = top.internal_port_pair("npu0", "ub1")
    assert edge.name == "ub:ub1:npu0:in" and reverse.name == "ub:ub1:npu0:out"
    assert edge.source == reverse.destination
    assert edge.destination == reverse.source
    assert edge.reverse == reverse.name and reverse.reverse == edge.name


def root_fixture(device=0, plane_count=2):
    planes = [
        {"addr_type": "EID", "addr": f"{(device + 1)*10 + p:032x}", "plane_id": f"plane_{p}",
         "ports": [f"{p}/5", f"{p}/6"]}
        for p in range(plane_count)
    ]
    return {"version": "2.0", "rank_count": 1, "rank_list": [{
        "device_id": device, "local_id": device, "level_list": [
            {"net_layer": 1, "net_instance_id": "superpod_-1", "net_type": "CLOS", "rank_addr_list": planes},
            {"net_layer": 2, "net_instance_id": "scale-out", "net_type": "CLOS",
             "rank_addr_list": [{"addr_type": "IPv4", "addr": "192.0.2.1", "plane_id": "0", "ports": ["0"]}]},
        ]
    }]}


def test_cann_root_info_parsing_and_explicit_plane_mapping():
    info = root_fixture()
    addresses = parse_root_info(info)
    assert [(x.net_layer, x.net_type, x.plane, x.ports) for x in addresses] == [
        (1, "CLOS", "plane_0", ("0/5", "0/6")), (1, "CLOS", "plane_1", ("1/5", "1/6")),
        (2, "CLOS", "0", ("0",)),
    ]
    docs = {f"npu{i}": root_fixture(i, i % 2 + 1) for i in range(4)}
    graph = build_topology(root_infos=docs, root_plane_map={
        (1, "superpod_-1", "plane_0"): "ub0", (1, "superpod_-1", "plane_1"): "ub1",
    })
    assert graph.membership["ub1"] == {"npu1", "npu3"}
    assert graph.rank_addresses["npu3"][0].device_id == 3
    bad = deepcopy(info)
    bad["rank_list"][0]["level_list"][0]["rank_addr_list"][0]["addr"] = "42"
    with pytest.raises(TopologyError, match="EID"):
        parse_root_info(bad)
    with pytest.raises(TopologyError, match="physical device"):
        build_topology(root_infos={"npu0": info, "npu1": info})


def test_cross_host_affinity_rejected():
    graph = build_topology("atlas950-64")
    mapping = {e.name: e.numa for e in graph.endpoints.values() if e.rank is not None}
    mapping["npu0"] = "numa2"
    with pytest.raises(TopologyError, match="same host"):
        build_topology("atlas950-64", numa_bindings=mapping)
