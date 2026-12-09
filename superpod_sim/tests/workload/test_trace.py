import json
from dataclasses import asdict, fields, replace

import pytest

from superpod_sim.frozen.engine_api import ArrivedRequest
from superpod_sim.workload.synth import SynthConfig, generate_synthetic
from superpod_sim.workload.trace import (
    RealTrace, RequestSLO, RequestTrace, SyntheticTrace, load_real_trace,
    read_real_jsonl, trace_source,
)


@pytest.fixture
def row():
    return RequestTrace("r", "s", 500, "m-v1", "a" * 64, "main", 100, 13,
                        "p", "d", RequestSLO(200, 300), ("agent",), prefix_tokens=16)


def test_policy_gets_only_frozen_projection_after_arrival(row):
    with pytest.raises(ValueError, match="has not arrived"):
        row.arrived(499)
    projected = row.arrived(500)
    assert type(projected) is ArrivedRequest
    assert {column.name for column in fields(projected)} == {
        "request_id", "arrival_ns", "input_tokens",
    }
    assert projected == row.arrived(501) == replace(row, output_tokens=111).arrived(500)
    assert not hasattr(projected, "output_tokens")
    assert not hasattr(projected, "prefix_signature")
    assert not hasattr(projected, "slo")
    assert not hasattr(projected, "__dict__")
    with pytest.raises(AttributeError):
        projected.request_id = "sneaky"


def test_fixed_arrivals_are_immutable_unique_and_ordered(row):
    with pytest.raises(ValueError, match="ordered"):
        SyntheticTrace((row, replace(row, request_id="q", arrival_ns=499)))
    with pytest.raises(ValueError, match="duplicate"):
        SyntheticTrace((row, row))
    with pytest.raises(TypeError, match="immutable"):
        RealTrace([row])
    # Same-tick input sequence is stable rather than sorted by request ID.
    trace = SyntheticTrace((replace(row, request_id="z"), row))
    assert [r.request_id for r in trace.requests] == ["z", "r"]


def test_real_ingest_is_typed_and_validated(tmp_path, row):
    path = tmp_path / "trace.jsonl"
    raw = json.dumps(asdict(row))
    path.write_text(raw + "\n", encoding="utf-8")
    trace = load_real_trace(path)
    assert trace == RealTrace((row,))
    assert trace_source(trace) == "real"
    assert trace_source(SyntheticTrace((row,))) == "synthetic"
    assert trace != SyntheticTrace((row,))
    with pytest.raises(ValueError, match="pre-anonymized"):
        RealTrace((replace(row, prefix_signature="not-a-digest"),))
    with pytest.raises(TypeError):
        trace_source((row,))
    for forbidden in ("prompt", "text", "input_ids", "future_topk", "top_k", "future_arrivals"):
        with pytest.raises(ValueError, match="line 1") as error:
            read_real_jsonl([json.dumps({**asdict(row), forbidden: "PRIVATE"})])
        assert "PRIVATE" not in str(error.value)
    with pytest.raises(ValueError, match="line 1"):
        read_real_jsonl([raw[:-1] + ', "output_tokens": 2}'])
    with pytest.raises(ValueError, match="line 1"):
        read_real_jsonl([json.dumps({**asdict(row), "tags": "tag"})])


def test_bad_timing_and_labels_are_rejected(row):
    class RichLabel(str):
        private_output_tokens = 991

    for patch in ({"arrival_ns": -1}, {"input_tokens": True}, {"output_tokens": 0},
                  {"prefix_tokens": 101}, {"request_id": "user's private text"},
                  {"parent_branch_id": "main"}, {"tags": ("pd", "pd")},
                  {"request_id": RichLabel("r")}):
        with pytest.raises(ValueError):
            replace(row, **patch)
    with pytest.raises(ValueError):
        RequestSLO(0, 1)


def test_multiturn_long_contexts_shared_prefix_and_pd_split():
    cfg = SynthConfig(seed=7, request_count=12, interarrival_ns=25, jitter_ns=7,
                      long_context_fraction=1, multiturn_fraction=1, agent_turns=(3, 3),
                      shared_prefix_fraction=1, prefix_families=1, branch_fraction=1)
    trace = generate_synthetic(cfg)
    assert trace == generate_synthetic(cfg)
    assert trace != generate_synthetic(replace(cfg, seed=3))
    assert len({r.session_id for r in trace.requests}) == 4
    assert len({r.prefix_signature for r in trace.requests}) == 1
    assert all("long_context" in r.tags and "agent_multiturn" in r.tags for r in trace.requests)
    assert {(r.prefill_instance, r.decode_instance) for r in trace.requests} == {("p", "d"), ("e", "e")}
    assert [(r.branch_id, r.parent_branch_id) for r in trace.requests[:3]] == [
        ("main", None), ("fork-1", "main"), ("fork-2", "fork-1"),
    ]
    assert [r.prefix_tokens for r in trace.requests] == [cfg.shared_prefix_tokens] * 12
    assert [r.arrival_ns // 25 for r in trace.requests] == list(range(12))
    assert trace.requests[1].arrival_ns < cfg.slo.ttft_ns


def test_prefix_skew_parameter_increases_hot_prefix_share():
    cfg = SynthConfig(seed=7, request_count=1000, prefix_families=10,
                      shared_prefix_fraction=1, multiturn_fraction=0, prefix_zipf_alpha=0)
    uniform = generate_synthetic(cfg)
    skewed = generate_synthetic(replace(cfg, prefix_zipf_alpha=4))
    def hottest(trace):
        from collections import Counter
        return Counter(r.prefix_signature for r in trace.requests).most_common(1)[0][1]
    assert hottest(uniform) < 150
    assert hottest(skewed) > 850
