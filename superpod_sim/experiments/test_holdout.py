"""P5: paired event replay, not a calibration claim."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from superpod_sim.experiments.holdout import (
    ARMS, FIT_DESIGN, HOLDOUT, METRICS, _split,
    measured_bias, paired_effects, run_arm, run_holdout,
)


def test_heldout_dimensions_do_not_leak_into_reserved_fit_partition():
    _split(FIT_DESIGN, HOLDOUT)
    with pytest.raises(ValueError, match="overlap"):
        _split((*FIT_DESIGN, HOLDOUT[0]), HOLDOUT)


def test_real_ub_sweep_reverses_policy_point_ranking(tmp_path):
    report = run_holdout(tmp_path, seeds=(43, 44), parameters=(4_000_000_000, 64_000_000_000))
    assert not report["robust_win"] and report["measured_bias"]["bias_ci95"] is None
    assert len(report["points"]) == 4 and len(report["runs"]) == 16
    flip, = [x for x in report["rank_flips"] if x["case"] == HOLDOUT[0].name]
    assert flip["low_effect"]["mean"] > 0 > flip["high_effect"]["mean"]
    assert flip["low_Bps"] == 4_000_000_000 and flip["high_Bps"] == 64_000_000_000
    assert all(set(x["effects"]) == set(METRICS) for x in report["points"])
    assert "不是硬件误差区间" in (tmp_path / "holdout.md").read_text(encoding="utf-8")

    a, b = [x for x in report["runs"]
            if x["case"] == HOLDOUT[0].name and x["ub_port_payload_rate_Bps"] == flip["low_Bps"]
            and x["seed"] == 43]
    assert (a["arm"], b["arm"]) == ARMS
    assert a["paired_config_sha256"] == b["paired_config_sha256"]
    assert a["config_sha256"] != b["config_sha256"]
    assert a["metrics"]["restore_payload_B"] == 0 < b["metrics"]["restore_payload_B"]
    assert (b["metrics"]["source_ub_egress_B"] - a["metrics"]["source_ub_egress_B"]
            == b["metrics"]["restore_payload_B"])
    run_dir = tmp_path / b["artifacts"]
    raw = (run_dir / "events.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == b["canonical_sha256"]
    events = [json.loads(line) for line in raw.splitlines()]
    submitted = {e["request"]: e["copy"] for e in events if e["event"] == "holdout_restore_submit"}
    assert submitted
    for rid, h in submitted.items():
        fence = next(i for i, e in enumerate(events) if e["event"] == "fence" and e["copy"] == h)
        published = next(i for i, e in enumerate(events) if e["event"] == "publish" and e["copy"] == h)
        start = next(i for i, e in enumerate(events) if e["event"] == "op_start"
                     and e.get("request") == rid and e.get("op") == "holdout_decode")
        assert fence < published < start


def test_seed_pair_cannot_mismatch_budget_trace_or_model():
    result = run_arm(HOLDOUT[0], 64_000_000_000, 43, ARMS[0])
    other = dict(result, paired_config_sha256="semantically-different")
    with pytest.raises(ValueError, match="settings"):
        paired_effects({43: result}, {43: other})
    with pytest.raises(ValueError, match="seed"):
        paired_effects({43: result}, {44: result})


def fixture_observations(runs):
    return dict(schema="p5-measured-service-v1", evidence_kind="measured_service",
                source="unit test fixture, not measured data", board="fake-test-board",
                software_version="test", fit_case_ids=["unrelated"],
                fit_settings_sha256=["c" * 64],
                observations=[{**x, "raw_measurement_sha256": "b" * 64,
                               "metrics": {k: max(0, n - 7) for k, n in x["metrics"].items()}}
                              for x in runs])


def test_bias_is_strictly_matched_and_fit_leakage_rejected():
    # Simulated records test the schema only; no fixture is delivered as evidence.
    runs = [run_arm(HOLDOUT[0], 64_000_000_000, s, arm) for s in (43, 44) for arm in ARMS]
    evidence = fixture_observations(runs)
    report = measured_bias(evidence, runs)
    assert report["measured_rows"] == 4
    assert all(x["metrics"]["ttft_p99_ns"]["bias"]["ci95"] == [7, 7]
               for x in report["summary"])
    leaked = dict(evidence, fit_case_ids=[HOLDOUT[0].name])
    with pytest.raises(ValueError, match="leakage"):
        measured_bias(leaked, runs)
    with pytest.raises(ValueError, match="leakage"):
        measured_bias(evidence, runs,
                      calibration_evidence=dict(fit_settings_sha256=[runs[0]["settings_sha256"]]))
    invalid = deepcopy(evidence)
    invalid["observations"][0]["paired_config_sha256"] = "x"
    with pytest.raises(ValueError, match="mismatch"):
        measured_bias(invalid, runs)
    with pytest.raises(ValueError, match="both arms"):
        measured_bias(dict(evidence, observations=evidence["observations"][:1]), runs)
    with pytest.raises(ValueError, match="HIXL"):
        measured_bias(dict(evidence, evidence_kind="hixl_batch_curve"), runs)


def test_replayed_case_is_deterministic_and_never_exports_measured_evidence():
    a = run_arm(HOLDOUT[1], 16_000_000_000, 43, ARMS[1])
    b = run_arm(HOLDOUT[1], 16_000_000_000, 43, ARMS[1])
    assert a == b
    assert measured_bias(None, (a,))["measured_rows"] == 0
