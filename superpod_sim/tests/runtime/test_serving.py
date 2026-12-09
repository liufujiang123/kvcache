"""P3 runtime gates: dependency ordering, state/traffic truth and reproducibility."""

from collections import defaultdict
import json
import os
import subprocess
import sys

import pytest

from superpod_sim.frozen.engine_api import ArrivedRequest, RestorePlan
from superpod_sim.runtime.serving import Instance, ServingConfig, ServingRuntime
from superpod_sim.simkernel.invariants import assert_byte_conservation
from superpod_sim.simkernel.kernel import SimKernel
from superpod_sim.topology.generator import build_topology
from superpod_sim.workload.profile import example_profile
from superpod_sim.workload.trace import RealTrace, RequestSLO, RequestTrace, SyntheticTrace


def _serving(*, instances=None, profile=None, **kwargs):
    sim = SimKernel()
    return ServingRuntime(sim, build_topology(), profile or example_profile(), instances or {
        "e": Instance(("npu0",)),
    }, config=ServingConfig(chunk_tokens=42, batch_wait_ns=0), **kwargs)


def _row(name="a", **kwargs):
    supplied = dict(request_id=name, session_id="session", arrival_ns=7,
                    model_version="synthetic-mixed-v1", prefix_signature="9" * 64,
                    branch_id="main", input_tokens=61, output_tokens=3,
                    prefill_instance="e", decode_instance="e", slo=RequestSLO(10**7, 10**7))
    return RequestTrace(**(supplied | kwargs))


def _events(runtime, name, **predicates):
    return [e for e in runtime.sim.record.events if e["event"] == name
            and all(e[k] == v for k, v in predicates.items())]


def test_cli_deterministic_and_request_latency_arithmetic(tmp_path):
    module = [sys.executable, "-m", "superpod_sim.runtime.serving", "--seed", "43", "--output"]
    for i in ("first", "second"):
        folder = tmp_path / i
        run = subprocess.run([*module, str(folder)], check=True, text=True, capture_output=True,
                             env=os.environ | {"PYTHONHASHSEED": "33" if i == "first" else "55"})
        result = json.loads(run.stdout)
        assert result["calibrated"] is False and result["numerical_model_execution"] is False
        assert result["trace_source"] == "synthetic" and result["open_loop"] is True
        assert result["completed"] == result["requests"] == 6
        requests = json.loads((folder / "requests.json").read_text())
        assert sum(row["slo_met"] for row in requests) == result["slo_met"]
        assert len({row["session_id"] for row in requests}) < len(requests)
        assert any(row["prefill_instance"] == row["decode_instance"] for row in requests)
        assert any(row["prefill_instance"] != row["decode_instance"] for row in requests)
        for row in requests:
            ticks = row["token_ticks_ns"]
            assert ticks == sorted(set(ticks))
            assert row["ttft_ns"] == ticks[0] - row["arrival_ns"]
            assert row["tpot_ns"] == (ticks[-1] - ticks[0]) / (len(ticks) - 1)
        traffic = json.loads((folder / "metrics.json").read_text())["resource_traffic"]
        assert any(row["resource"].startswith("ub:") and row["kind"] for row in traffic)
    for name in ("events.jsonl", "requests.json", "metrics.json", "summary.json", "config.json"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_full_linear_swa_sparse_csa_per_step_and_allocation_cleanup():
    runtime = _serving()
    runtime.submit(SyntheticTrace((_row(),)))
    runtime.sim.run()
    assert runtime.summary()["completed"] == 1
    full = _events(runtime, "serving_reserve", layer="full", state_kind="kv")
    assert [r["pos"] for r in full] == [0, 1, 2, 3]  # ceil(64 / 16) blocks
    linear = _events(runtime, "linear_update", layer="linear")
    assert len({r["allocation"] for r in linear}) == 1
    checkpoints = _events(runtime, "checkpoint_ready", layer="linear")
    assert [r["boundary"] for r in checkpoints] == [16, 32, 48, 64]
    assert len({r["allocation"] for r in checkpoints}) == 4
    assert not any(r["allocation"] == linear[0]["allocation"] for r in checkpoints)

    reclaimed = _events(runtime, "swa_reclaim")
    assert reclaimed and all(r["block_end"] <= r["retain_after"] for r in reclaimed)
    assert all(r["completed_boundary"] - r["retain_after"] == 32 for r in reclaimed)

    for layer in ("sparse", "csa"):
        choices = _events(runtime, "sparse_selection", layer=layer)
        assert [r["query"] for r in choices] == list(range(1, 65))
        assert len({tuple(r["selected_blocks"]) for r in choices if r["block_count"] == 4}) > 1
        index_events = _events(runtime, "op_complete", op=f"index:{layer}")
        assert all(any(event["tick_ns"] == r["tick_ns"] for event in index_events) for r in choices)
        assert _events(runtime, "serving_reserve", layer=layer, state_kind="index")
    cost = runtime.result()[0]["state_bytes"]
    assert min(cost["sparse_index_hbm_read_bytes"], cost["sparse_workset_hbm_read_bytes"]) > 0
    assert not runtime.sim.resources.allocations
    assert_byte_conservation(runtime.sim)


def test_swa_unfinished_consumer_and_future_sparse_query_fail_closed():
    runtime = _serving()
    runtime.submit(SyntheticTrace((_row(),)))
    job = runtime._requests[0]
    with pytest.raises(AssertionError, match="before consumer completion"):
        runtime._swa_reclaim(job, 0, consumer_done=False)
    job.selected["sparse", 0] = 999
    with pytest.raises(AssertionError, match="never from a future query"):
        runtime.sim.run()


def test_open_loop_probe_gets_exact_signed_fields_and_no_future():
    seen = []
    class Probe:
        def select_prefix(self, request, ready_bundles, routes, views):
            assert type(request) is ArrivedRequest
            assert not hasattr(request, "output_tokens")
            assert not hasattr(request, "prefix_signature")
            assert not ready_bundles and not routes
            assert not hasattr(views, "global_prefix_index")
            seen.append((request.request_id, request.arrival_ns))
            return RestorePlan()

    runtime = _serving(prefix_probe=Probe())
    first, future = _row(), _row("b", arrival_ns=10**8, output_tokens=50)
    runtime.submit(RealTrace((first, future)))
    with pytest.raises(ValueError, match="do not mix"):
        runtime.submit(SyntheticTrace((first,)))
    runtime.sim.run(until_ns=10**6)
    assert seen == [(first.request_id, first.arrival_ns)]
    assert runtime.summary()["trace_source"] == "real"
    assert runtime.result()[0]["trace_source"] == "real"
    assert runtime.sim.record.cpu_ns_by_kind["policy"] > 0


def test_two_source_shards_reshard_to_new_tp_with_ack_barrier():
    # Three cards: p has one PP group w/ TP2; d holds its target shards at TP1.
    runtime = _serving(instances={"p": Instance(("npu0", "npu1"), tp=2, ep=2),
                                  "d": Instance(("npu2",))})
    runtime.submit(SyntheticTrace((_row(prefill_instance="p", decode_instance="d"),)))
    runtime.sim.run()
    assert runtime.summary()["completed"] == 1
    waiting, = _events(runtime, "pd_waiting_ack")
    commit, = _events(runtime, "pd_committed")
    first_decode = _events(runtime, "decode_start")[0]
    assert waiting["tick_ns"] < commit["tick_ns"] < first_decode["tick_ns"]
    assert _events(runtime, "op_complete", op="reshard_pack")
    assert _events(runtime, "op_complete", op="reshard_unpack")
    assert _events(runtime, "cpu_complete", kind="serving_pd_ack")

    extents = _events(runtime, "reshard_extent")
    target = defaultdict(list)
    for edge in extents:
        key = edge["state_kind"], edge["layer"], edge["pos"], edge["dst"]
        target[key].append(edge)
    assert len(target) == waiting["shards"] > 2
    full = target["kv", "full", 0, "npu2"]
    assert {edge["src"] for edge in full} == {"npu0", "npu1"}
    cursor = 0
    for edge in sorted(full, key=lambda e: e["target_offset_bytes"]):
        assert edge["target_offset_bytes"] == cursor
        cursor += edge["bytes"]
    assert cursor == runtime.profile.layers[0].state_payload_bytes("kv", 1)
    assert not runtime.sim.resources.allocations
    assert_byte_conservation(runtime.sim)


def test_pipeline_stage_link_is_a_required_copy():
    runtime = _serving(instances={"e": Instance(("npu0", "npu1"), pp=2)})
    runtime.submit(SyntheticTrace((_row(input_tokens=12, output_tokens=1),)))
    runtime.sim.run()
    assert runtime.summary()["completed"] == 1 and runtime.summary()["tpot_ns"]["sample_count"] == 0
    pipelines = _events(runtime, "pipeline_copy")
    assert len(pipelines) == 2
    assert all((edge["src"], edge["dst"]) == ("npu0", "npu1") for edge in pipelines)
    assert runtime.sim.record.resource_bytes["hbm:npu1:write"] >= sum(e["bytes"] for e in pipelines)


def test_pipeline_layout_can_change_during_pd_handoff():
    runtime = _serving(instances={"p": Instance(("npu0", "npu1"), pp=2),
                                  "d": Instance(("npu2",))})
    runtime.submit(SyntheticTrace((_row(input_tokens=13, output_tokens=2,
                                        prefill_instance="p", decode_instance="d"),)))
    runtime.sim.run()
    assert runtime.summary()["completed"] == 1
    pipeline, = _events(runtime, "pipeline_copy")
    handover, = _events(runtime, "serving_handoff")
    commit, = _events(runtime, "pd_committed")
    assert (pipeline["src"], pipeline["dst"]) == ("npu0", "npu1")
    assert (handover["src_grid"], handover["dst_grid"]) == ([1, 2, 1], [1, 1, 1])
    assert pipeline["tick_ns"] < handover["tick_ns"] < commit["tick_ns"]
    assert {edge["src"] for edge in _events(runtime, "reshard_extent")} == {"npu0", "npu1"}
    assert {edge["dst"] for edge in _events(runtime, "reshard_extent")} == {"npu2"}


def test_inflight_policy_admission_is_not_hidden_from_arrival_denominator():
    class Probe:
        def select_prefix(self, request, ready_bundles, routes, views):
            return RestorePlan()
    runtime = _serving(prefix_probe=Probe())
    runtime.submit(SyntheticTrace((_row(),)))
    runtime.sim.run(until_ns=7)
    assert runtime.summary()["requests"] == 1
    assert runtime.summary()["pending"] == 1
    assert runtime.summary()["slo_met"] == 0
