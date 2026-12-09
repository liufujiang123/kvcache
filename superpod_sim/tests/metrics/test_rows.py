"""P4 measurement tests: deterministic denominators, valid receipts, no pseudo-hits."""
import json
from fractions import Fraction

import pytest

from superpod_sim.metrics.rows import build_rows, canonical_bytes, HITS


def request(rid, ticks, *, inp=8, arrival=0, state="completed", target=100):
    return dict(request_id=rid, arrival_ns=arrival, input_tokens=inp,
                token_ticks_ns=ticks, status=state, ttft_target_ns=target,
                tpot_target_ns=target, trace_source="synthetic")


def collect(rows, **kw):
    return build_rows(rows, start_ns=0, end_ns=100, **kw)


def test_request_quantiles_not_pooled_itls_and_single_not_in_tpot():
    rows = [request("a",[4,5,6,21]),request("b",[12,22]),request("c",[1])]
    out = collect(rows)
    s = out["summary"]
    assert s["ttft_ns"] == dict(sample_count=3,p50=4,p99=12)
    assert s["tpot_ns"] == dict(sample_count=2,p50=[17,3],p99=10)
    assert s["itl_ns"] == dict(sample_count=4,p50=1,p99=15)
    assert s["single_token_completed"] == 1
    assert out["requests"][2]["tpot_ns"] is None
    assert s["slo_goodput_output_tps"] == 70_000_000 and s["slo_goodput_rps"] == 30_000_000


def test_rejected_and_pending_in_attainment_but_not_completed_sample_or_goodput():
    rows = [request("complete",[5],target=3),request("good",[2,5],target=3),
            request("partial",[2],state="decode"),request("bad",[],state="rejected")]
    rows[-1]["finish_ns"] = 8
    s = collect(rows)["summary"]
    assert s["ttft_ns"]["sample_count"] == 2
    assert s["tpot_ns"]["sample_count"] == 1
    assert s["slo_attainment"] == [1,4] and s["slo_met"] == 1
    assert s["completed_output_tps"] == 30_000_000 and s["slo_goodput_output_tps"] == 20_000_000
    assert s["max_observed_concurrency"] == 4


def test_exact_three_nonadditive_hit_rates_real_work_and_cost():
    rows = [request("short",[1],inp=2),request("long",[5,6],inp=8)]
    ev = {"short": dict(zip(HITS,(2,1,0)), recomputed_tokens=10,instance_ns=250000000),
          "long": dict(zip(HITS,(1,0,0)), recomputed_tokens=6,instance_ns=500000000)}
    out = collect(rows, request_evidence=ev)
    kv, state, sparse = (out["hits"][k] for k in HITS)
    assert kv["request_mean_ratio"] == [9,16] and kv["token_weighted_ratio"] == [3,10]
    assert state["request_mean_ratio"] == [1,4] and sparse["reused_tokens"] == 0
    assert out["summary"]["recomputed_tokens"] == 16
    assert out["summary"]["mean_cost_token_instance_seconds"] == [23,8]
    assert out["requests"][0]["request_id"] == "long"
    assert out["requests"][0]["cost_token_instance_seconds"] == 5
    assert canonical_bytes(out) == canonical_bytes(collect(reversed(rows),request_evidence=dict(reversed(ev.items()))))
    assert json.loads(canonical_bytes(out)) == out


def test_incomplete_instrumentation_not_imputed_as_zero_or_complete_case_bias():
    rows = [request("a",[1]),request("b",[1])]
    out = collect(rows, request_evidence={"a":{"full_kv_hit_tokens":0, "recomputed_tokens":0}})
    kv = out["hits"][HITS[0]]
    assert kv["observed_requests"] == 1 and kv["reused_tokens"] is None
    assert kv["request_mean_ratio"] is None and kv["token_weighted_ratio"] is None
    assert out["summary"]["recomputed_tokens"] is None
    assert out["requests"][1]["full_kv_hit_tokens"] is None
    assert out["resources"] is None and out["requests"][0]["waits"] is None
    assert out["candidate_failures"] is None and out["allocation"]["failure_rate"] is None


def test_actual_candidate_reasons_failure_and_fragmentation_snapshots():
    out = collect([], fragmentation={"within_subpool":(3,12),"between_bands":(0,0)},
                  allocation=(2,7), candidate_failures={"stale":1,"no_ready":2})
    assert out["fragmentation"]["within_subpool"]["ratio"] == [1,4]
    assert out["fragmentation"]["between_bands"]["ratio"] is None
    assert out["candidate_failures"] == {"no_ready":2,"stale":1}
    assert out["allocation"] == {"failed":2,"attempts":7,"failure_rate":[2,7]}


def test_no_traffic_no_requests_zero_duration():
    out = build_rows([],start_ns=10,end_ns=10,allocation=(0,0),candidate_failures={})
    assert out["summary"]["slo_goodput_rps"] is None
    assert out["summary"]["slo_attainment"] is None
    assert out["summary"]["ttft_ns"]["p50"] is None
    assert out["candidate_failures"] == {}
    assert out["allocation"] == {"failed":0,"attempts":0,"failure_rate":None}


@pytest.mark.parametrize(("rows","kwargs"), [
    ([request("r",[3,2])],{}),
    ([request("r",[102])],{}),
    ([request("r",[3],arrival=4)],{}),
    ([request("r",[])],{}),
    ([request("r",[3]),request("r",[3])],{}),
    ([request("r",[3])],{"request_evidence":{"other":{}}}),
    ([request("r",[3])],{"request_evidence":{"r":{"full_kv_hit_tokens":9}}}),
    ([request("r",[3])],{"request_evidence":{"r":{"checkpoint_hit_tokens":True}}}),
    ([request("r",[3]),dict(request("s",[5]),trace_source="real")],{}),
    ([request("r",[3])],{"fragmentation":{"between_bands":(2,1)}}),
    ([request("r",[3])],{"allocation":(2,1)}),
    ([dict(request("r",[3]),finish_ns=1)],{}),
    ([dict(request("r",[3]),emitted_tokens=2)],{}),
])
def test_faulty_evidence_rejected(rows,kwargs):
    with pytest.raises((ValueError,TypeError)):
        collect(rows,**kwargs)


def test_release_and_arrival_same_tick_uninflated_concurrency():
    s = collect([request("a",[12]),request("b",[14],arrival=12)])["summary"]
    assert s["max_observed_concurrency"] == 1


def test_real_p1_p3_recorder_matches_every_physical_debit():
    from superpod_sim.runtime.serving import lab_smoke
    runtime = lab_smoke(seed=16)
    sim = runtime.sim
    out = build_rows(runtime.result(),start_ns=0,end_ns=sim.now_ns,sim=sim)
    def exact(q):
        return Fraction(*q) if isinstance(q,list) else Fraction(q)
    totals = {r["resource"]:exact(r["bytes"]) for r in out["resources"]}
    assert totals == {rid:sim.record.resource_bytes.get(rid,0) for rid in sim.resources.bandwidth}
    assert all(0 <= exact(r["service_utilization"]) <= 1 for r in out["resources"])
    assert any(r["kind"] == "hbm" and totals[r["resource"]]>0 for r in out["resources"])
    assert out["cpu_ns_by_kind"] == sim.record.cpu_ns_by_kind and sum(out["cpu_ns_by_kind"].values()) > 0
    assert out["memory_at_end"]
    assert all(m["capacity_bytes"]==m["live_allocated_bytes"]+m["reserved_bytes"]+m["free_bytes"]
               for m in out["memory_at_end"])
    assert [r["waits"] for r in out["requests"]] != [None]*len(out["requests"])
    assert out["summary"]["ttft_ns"]["p99"]==runtime.summary()["ttft_ns"]["p99"]
    with pytest.raises(ValueError,match="whole-run"):
        build_rows(runtime.result(),start_ns=1,end_ns=sim.now_ns,sim=sim)


def test_effective_payload_requires_deduplicated_semantic_evidence():
    from superpod_sim.simkernel.kernel import SimKernel
    sim = SimKernel()
    sim.add_memory("hbm", 20, reserved_bytes=4)
    sim.Alloc("hbm",8,1)
    def report(payload=None):
        return build_rows([],start_ns=0,end_ns=sim.now_ns,sim=sim,
                          memory_payload_bytes=payload)["memory_at_end"][0]
    assert report()["effective_payload_utilization"] is None
    measured = report({"hbm":6})
    assert measured["live_allocated_ratio"] == [2,5]
    assert measured["effective_payload_utilization"] == [3,10]
    with pytest.raises(ValueError):
        report({"hbm":9})


def test_fund_mapping_export_names_targets_and_nonclaim():
    from superpod_sim.metrics.rows import fund_mapping_markdown
    text = fund_mapping_markdown()
    assert text.startswith("# 基金") and "模拟趋势，不承诺" in text
    assert all(k in text for k in ("≥10%", "≥15%", "子池内/带间", "成本", "ITL"))
