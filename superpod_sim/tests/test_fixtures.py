"""P0 structural checks and arithmetic for fixtures; not a flow solver."""

from collections import Counter
from fractions import Fraction
from importlib.resources import files
from pathlib import Path

import pytest
import yaml


GOLDENS = Path(__file__).parent / "golden"
SIZE = 10**9
RATE = 100 * SIZE
NS_IN_SECOND = 10**9


def test_synthetic_profile_completeness_and_provenance():
    profile = yaml.safe_load(files("superpod_sim.params").joinpath("lab4.yaml").read_text())
    assert (profile["schema_version"], profile["profile"], profile["mode"]) == (1, "lab-4", "explore")

    params = profile["parameters"]
    refs = profile["reference_limits"]
    required = {
        "cpu_numa_domain_count", "cpu_cores_per_numa", "cpu_scheduler_workers_per_numa",
        "cpu_submit_workers_per_numa", "cpu_completion_workers_per_numa", "cpu_tokenize_ns_per_token",
        "cpu_batch_setup_ns", "cpu_launch_ns", "cpu_registration_ns", "cpu_completion_ns",
        "ddr_capacity_per_numa", "ddr_pinned_staging_capacity_per_numa", "ddr_read_rate",
        "ddr_write_rate", "ddr_shared_rate", "numa_bridge_rate", "numa_bridge_latency",
        "npu_count", "npu_numa_binding", "aicpu_slots_per_npu", "npu_stream_slots",
        "cube_service_rate", "vector_service_rate", "hbm_capacity_per_npu", "hbm_reserved_per_npu",
        "hbm_read_rate", "hbm_write_rate", "hbm_shared_rate", "dma_send_slots",
        "dma_receive_slots", "dma_queue_depth", "dma_setup_latency", "host_device_path_rate",
        "host_device_path_latency", "ub_plane_count", "ub_plane_membership", "ub_port_payload_rate",
        "ub_port_latency", "ub_endpoint_injection_rate", "ub_endpoint_ejection_rate",
        "ub_switch_egress_rate", "local_copy_enabled", "registered_async_copy_enabled",
        "staged_copy_enabled", "device_initiated_copy_enabled", "mapped_remote_load_store_enabled",
        "remote_ddr_access_enabled", "cross_superpod_roce_enabled", "nvme_backing_enabled",
    }
    assert required == set(params)
    assert refs.keys() == {
        "hbm_950dt_capacity", "hbm_950dt_peak", "atlas950_64_ub_peak_per_npu",
    }
    evidence = {
        "value", "unit", "scope", "direction", "source", "source_version", "confidence", "label",
    }
    for entry in (*params.values(), *refs.values()):
        assert set(entry) == evidence
        assert all(isinstance(entry[key], str) and entry[key] for key in evidence - {"value"})
        assert entry["label"] != "MEASURED"
    assert {entry["label"] for entry in params.values()} == {"ASSUMED", "UNSUPPORTED"}
    assert all(entry["label"] == "SPEC_PEAK" for entry in refs.values())
    assert refs["atlas950_64_ub_peak_per_npu"]["direction"] == "bidirectional_aggregate"
    assert params["ub_port_payload_rate"]["direction"] == "each_direction"
    for name in required:
        if name.endswith("_enabled"):
            assert type(params[name]["value"]) is bool
            if params[name]["label"] == "UNSUPPORTED":
                assert params[name]["value"] is False
    assert all(
        params[name]["value"] <= refs["hbm_950dt_peak"]["value"]
        for name in ("hbm_read_rate", "hbm_write_rate", "hbm_shared_rate")
    )

    topology = params["npu_numa_binding"]["value"]
    planes = params["ub_plane_membership"]["value"]
    assert len(topology) == params["npu_count"]["value"] == 4
    assert len(set(topology.values())) == params["cpu_numa_domain_count"]["value"] == 2
    assert len(planes) == params["ub_plane_count"]["value"] == 2
    assert all(set(plane) == set(topology) and len(plane) == len(topology) for plane in planes.values())
    for capacity, reserved in (
        ("hbm_capacity_per_npu", "hbm_reserved_per_npu"),
        ("ddr_capacity_per_numa", "ddr_pinned_staging_capacity_per_numa"),
    ):
        assert params[capacity]["unit"] == params[reserved]["unit"] == "B"
        assert 0 <= params[reserved]["value"] < params[capacity]["value"]


def test_three_golden_cases_have_paper_derivations():
    assert {fixture.stem for fixture in GOLDENS.glob("*.yaml")} == {
        "shared_egress", "independent_egress", "duplex",
    }
    for fixture in GOLDENS.glob("*.yaml"):
        lines = fixture.read_text().splitlines()
        assert lines[0].startswith("# ")
        assert len(lines) <= 20


@pytest.mark.parametrize("scenario", ["shared_egress", "independent_egress", "duplex"])
def test_expected_completion_and_resource_bytes(scenario):
    fixture = yaml.safe_load((GOLDENS / f"{scenario}.yaml").read_text())
    assert fixture["id"] == scenario
    assert fixture["startup_ns"] == 0
    a, b = fixture["flows"]
    assert (a["id"], b["id"]) == ("a", "b")
    assert a["start_ns"] == 0
    assert b["start_ns"] == (0 if scenario == "duplex" else 5_000_000)
    assert a["bytes"] == b["bytes"] == SIZE
    assert a["weight"] == b["weight"] == 1
    for flow in (a, b):
        assert len(flow["path"]) == 1
        assert fixture["capacities_Bps"][flow["path"][0]] == RATE
    ideal_duration = Fraction(SIZE * NS_IN_SECOND, RATE)
    if scenario == "shared_egress":
        assert fixture["capacities_Bps"].keys() == {"egress"}
        assert a["path"] == b["path"] == ["egress"]
        overlap_remaining = SIZE - Fraction(b["start_ns"] * RATE, NS_IN_SECOND)
        overlap_duration = Fraction(overlap_remaining * NS_IN_SECOND, RATE // 2)
        a_end = b["start_ns"] + overlap_duration
        b_end = a_end + ideal_duration - overlap_duration / 2
    else:
        assert a["path"] != b["path"]
        if scenario == "duplex":
            assert (a["path"], b["path"]) == (["port_ab"], ["port_ba"])
        assert set(a["path"] + b["path"]) == set(fixture["capacities_Bps"])
        a_end = a["start_ns"] + ideal_duration
        b_end = b["start_ns"] + ideal_duration
    assert fixture["expected_completion_ns"] == {"a": a_end, "b": b_end}

    physical_bytes = Counter()
    for flow in (a, b):
        for resource in flow["path"]:
            physical_bytes[resource] += flow["bytes"]
    assert fixture["expected_bytes_by_resource"] == physical_bytes
