"""Calibration fixtures exercise admission, not measurements of 950 hardware."""
from dataclasses import asdict, replace
from hashlib import sha256
import json

import pytest

from superpod_sim.experiments.calibrate import (
    CalibrationError, DEVICE_MEASURED, FITTED_FALLBACK, PUBLIC_SEED, SERVICE_UNITS,
    OperatorKey, OperatorWork, Target, hixl_seed, load_calibration, settings_sha256,
)
from superpod_sim.fabric.bandwidth import HIXL_SOURCE, Label, load_profile
from superpod_sim.topology.generator import build_topology


TARGET = Target("atlas950-64", "fixture-950DT", "fixture-rank-map", "fixture-CANN",
                "fixture-driver", "fixture-fw")
KEY = OperatorKey("synthetic-model@v0", "decode", "bf16", 8, 1, 2048, "same_host", "isolated")
WORK = OperatorWork(10**9, 10**8, 4096, 1024, 1000)


def fit_row(case_id, value, unit, scope, direction):
    return dict(case_id=case_id, value=value, unit=unit, scope=scope, direction=direction,
                source="synthetic parser fixture only", raw_sha256=sha256(case_id.encode()).hexdigest(),
                settings={"case_fixture": case_id, "seed": 17})


def device_doc(*, complete=False):
    base = load_profile(TARGET.profile)
    params = {n: p for n, p in base.parameters.items()
              if p.unit in SERVICE_UNITS and (complete or n == "ddr_read_rate")}
    rows = [dict(fit_row(n, p.value, p.unit, p.scope, p.direction), name=n, kind="service")
            for n, p in params.items()]
    rows.extend(dict(fit_row(f"operator-{load}", val, "ns", "operator_single_invocation", "n/a"),
                     key=asdict(replace(KEY, load=load)), kind="operator")
                for load, val in (("isolated", 317), ("mixed_ep", 635)))
    return {"schema_version": 1, "origin": DEVICE_MEASURED, "target": asdict(TARGET), "fit": rows}


def write(tmp_path, doc):
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_pinned_batch_raw_units_exact_size_workers_direction_and_scope():
    p = hixl_seed(protocol="UB_RTP", direction="D2rD", block_bytes=16384)
    assert p.batch_Bps == 16_603_000_000
    assert p.source == HIXL_SOURCE and p.provenance == PUBLIC_SEED
    pull = hixl_seed(protocol="UB_RTP", direction="rD2D", block_bytes=16384)
    assert pull.batch_Bps == 16_567_000_000
    assert hixl_seed(protocol="UBOE", direction="D2rD", workers=1,
                     block_bytes=16384).batch_Bps != hixl_seed(
        protocol="UBOE", direction="D2rD", workers=4, block_bytes=16384).batch_Bps


@pytest.mark.parametrize("change", [
    {"protocol": "RoCE"}, {"direction": "bidirectional"}, {"workers": 4},
    {"block_bytes": 16000}, {"workers": True}, {"scope": "cross-cabinet"}, {"block_bytes": True},
])
def test_hixl_has_no_unauthorized_interpolation_or_path_fallback(change):
    with pytest.raises(CalibrationError):
        hixl_seed(**({"protocol": "UB_RTP", "direction": "D2rH", "workers": None,
                     "block_bytes": 16384} | change))


def test_explore_operator_fallback_is_bounded_labeled_and_distinct_from_hixl():
    bundle = load_calibration()
    value = bundle.operator(KEY, fallback=WORK)
    assert value.provenance == FITTED_FALLBACK and value.case_id is None
    assert value.bounds_ns[0] < value.latency_ns < value.bounds_ns[1]
    assert value.latency_ns >= WORK.fixed_ns
    ev = bundle.evidence()
    assert ev == load_calibration().evidence() and ev["claim"] == "UNCALIBRATED_EXPLORATION"
    assert ev["fit_case_ids"] == []
    assert ev["public_seed"]["unit"] == "batch_B/s" and not ev["public_seed"]["usable_for_copy_latency"]
    assert not ev["operator_fallback"]["vidur_gpu_fit_error_transferred"]
    with pytest.raises(CalibrationError, match="missing exact measured"):
        bundle.operator(KEY)


def test_explicit_measured_matches_exact_scope_and_exposes_disjoint_input_identity(tmp_path):
    doc = device_doc()
    path = write(tmp_path, doc)
    bundle = load_calibration(measured_path=path, target=TARGET)
    assert bundle.profile.parameters["ddr_read_rate"].label is Label.MEASURED
    assert bundle.profile.parameters["ddr_write_rate"].label is Label.ASSUMED
    assert not bundle.profile.calibrated
    value = bundle.operator(KEY, fallback=WORK)
    assert value.provenance == DEVICE_MEASURED and value.latency_ns == 317
    assert value.bounds_ns == (317, 317)  # exact provided point, not a CI
    assert bundle.operator(replace(KEY, load="mixed_ep")).latency_ns == 635
    assert bundle.operator(replace(KEY, context_tokens=2560), fallback=WORK).provenance == FITTED_FALLBACK
    ev = bundle.evidence()
    assert ev["fit_case_ids"] == sorted(r["case_id"] for r in doc["fit"])
    assert ev["fit_settings_sha256"] == sorted(settings_sha256(r["settings"]) for r in doc["fit"])
    assert ev["measured_sha256"] == sha256(path.read_bytes()).hexdigest()
    with pytest.raises(CalibrationError, match="exact match|exactly match"):
        load_calibration(measured_path=path, target=replace(TARGET, firmware="another"))
    with pytest.raises(CalibrationError, match="independent exact target"):
        load_calibration(measured_path=path)


def test_calibrated_has_no_public_seed_or_operator_fallback(tmp_path):
    with pytest.raises(CalibrationError, match="calibrated needs exact measured.*ddr_"):
        load_calibration(mode="calibrated")
    with pytest.raises(CalibrationError, match="calibrated needs exact measured"):
        load_calibration(mode="calibrated", target=TARGET, measured_path=write(tmp_path, device_doc()))
    path = write(tmp_path, device_doc(complete=True))
    bundle = load_calibration(mode="calibrated", target=TARGET, measured_path=path,
                              required_operators=(KEY,))
    assert bundle.profile.calibrated and build_topology(bundle.profile).profile.mode == "calibrated"
    assert not bundle.evidence()["missing_service"] and not bundle.evidence()["operator_fallback"]["enabled"]
    unseen = replace(KEY, batch=7)
    with pytest.raises(CalibrationError, match="missing operator points"):
        load_calibration(mode="calibrated", measured_path=path, target=TARGET,
                         required_operators=(unseen,))
    with pytest.raises(CalibrationError, match="missing exact"):
        bundle.operator(unseen, fallback=WORK)


@pytest.mark.parametrize("update", [
    {"direction": "write"}, {"unit": "batch_B/s"}, {"unit": "GB/s"},
    {"scope": "unknown cross-cabinet"}, {"value": True}, {"value": 0}, {"value": 2.1},
    {"source": HIXL_SOURCE}, {"raw_sha256": "not a digest"}, {"name": "npu_fp16_peak"},
    {"name": "remote_ddr_access_enabled"}, {"settings": {}}, {"settings": {"x": float("nan")}},
])
def test_measured_rejects_bad_units_scope_direction_source_and_unsupported(tmp_path, update):
    doc = device_doc()
    doc["fit"][0].update(update)
    with pytest.raises(CalibrationError):
        load_calibration(measured_path=write(tmp_path, doc), target=TARGET)


@pytest.mark.parametrize("update", [
    {"unit": "ms"}, {"value": 0}, {"scope": "amortized_batch"}, {"direction": "out"},
])
def test_measured_operator_boundary_rejects_batch_faked_as_single_invocation(tmp_path, update):
    doc = device_doc()
    doc["fit"][-1].update(update)
    with pytest.raises(CalibrationError):
        load_calibration(measured_path=write(tmp_path, doc), target=TARGET)


def test_duplicate_calibration_keys_and_cases_rejected(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(CalibrationError, match="duplicate JSON"):
        load_calibration(measured_path=path, target=TARGET)
    doc = device_doc()
    doc["fit"].append(doc["fit"][-1].copy())
    with pytest.raises(CalibrationError, match="duplicate case"):
        load_calibration(measured_path=write(tmp_path, doc), target=TARGET)
