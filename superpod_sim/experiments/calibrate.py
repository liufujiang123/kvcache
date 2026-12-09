"""P5 calibration admission, not calibration results or a simulator clock.

Three separate evidence sources:
* P2 pinned, synchronous two-endpoint HIXL batch throughput.
* Explicitly supplied on-device measured service parameters / operator curves.
* Explore-only analytical operator fallback with bounded P2 input assumptions.

No HIXL table row (even fitted) becomes per-copy startup, cross-cabinet P99,
or a service-rate override. No external dataset is included in this module.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from ..fabric.bandwidth import (
    Evidence, HIXL_COMMIT, HIXL_DIRECTIONS, HIXL_SOURCE, Label, Profile,
    load_hixl_curves, load_profile, parse_profile,
)


PUBLIC_SEED = "p2_pinned_hixl_batch"
DEVICE_MEASURED = "device_measured"
FITTED_FALLBACK = "explore_operator_service_proxy"
SERVICE_UNITS = frozenset({"B/s", "FLOP/s", "ns", "ns/token"})
HIXL_SCOPE = "950PR/950DT grouped, single machine, two endpoints, hixl_cs synchronous"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class CalibrationError(ValueError):
    """Bad, missing, or mismatched calibration data."""


def _text(x):
    return type(x) is str and bool(x) and x.strip() == x


def _int(x, minimum=0):
    return type(x) is int and x >= minimum


def settings_sha256(settings):
    """Documented JSON canonicalization for replay and independent holdouts."""
    try:
        data = json.dumps(settings, ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CalibrationError("settings must be finite JSON values with string keys") from exc
    # JSON input is checked on parsing; round-trip guards programmatic input too.
    if json.loads(data.decode("utf-8")) != settings:
        raise CalibrationError("settings must be losslessly representable as JSON")
    return sha256(data).hexdigest()


def _decode(path):
    def unique_dict(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise CalibrationError(f"duplicate JSON calibration key {k!r}")
            obj[k] = v
        return obj
    try:
        raw = Path(path).read_bytes()
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_dict), sha256(raw).hexdigest()
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot load calibration JSON: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Target:
    """Deployment identity: exact values, never wildcard or prefix matching."""
    profile: str
    accelerator: str
    topology: str
    cann: str
    driver: str
    firmware: str

    def __post_init__(self):
        if any(not _text(v) or v in {"*", "any", "unknown"} for v in asdict(self).values()):
            raise CalibrationError("explicit profile, SKU, topology, CANN, driver and firmware required")


@dataclass(frozen=True, slots=True)
class OperatorKey:
    """One measured curve point with all binding dimensions explicit."""
    model: str
    phase: str
    dtype: str
    batch: int
    query_tokens: int
    context_tokens: int
    placement: str
    load: str

    def __post_init__(self):
        if (any(not _text(v) or v in {"*", "any", "unknown"}
                for v in (self.model, self.phase, self.dtype, self.placement, self.load))
                or self.phase not in {"prefill", "decode"}
                or not _int(self.batch, 1) or not _int(self.query_tokens, 1)
                or not _int(self.context_tokens)):
            raise CalibrationError("invalid operator model/phase/dtype/shape/placement/load")


@dataclass(frozen=True, slots=True)
class OperatorWork:
    """Transparent explore-only synthetic unit work; not inferred from shape."""
    cube_flops: int
    vector_flops: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    fixed_ns: int

    def __post_init__(self):
        if not all(_int(v) for v in asdict(self).values()):
            raise CalibrationError("operator work must be nonnegative integer FLOPs/bytes/ns")


@dataclass(frozen=True, slots=True)
class OperatorValue:
    latency_ns: int
    bounds_ns: tuple[int, int]
    provenance: str
    case_id: str | None = None


@dataclass(frozen=True, slots=True)
class BatchPoint:
    protocol: str
    direction: str
    workers: int | None
    block_bytes: int
    batch_Bps: int
    scope: str = HIXL_SCOPE
    source: str = HIXL_SOURCE
    source_version: str = HIXL_COMMIT
    provenance: str = PUBLIC_SEED


def hixl_seed(*, protocol, direction, workers=None, block_bytes, scope=HIXL_SCOPE):
    """One exact HIXL data point, never an interpolated actual measurement."""
    if scope != HIXL_SCOPE or direction not in HIXL_DIRECTIONS or not _int(block_bytes, 1):
        raise CalibrationError("HIXL source only covers its pinned single-machine batch scope")
    if workers is not None and (type(workers) is not int or workers not in (1, 4)):
        raise CalibrationError("HIXL channel count must match a measured batch")
    for curve in load_hixl_curves():
        if ((curve.protocol, curve.workers, curve.direction, curve.scope) ==
                (protocol, workers, direction, scope)) and curve.complete:
            for n, bps in curve.points_Bps:
                if n == block_bytes:
                    return BatchPoint(protocol, direction, workers, n, round(bps))
    raise CalibrationError("no HIXL batch point for these exact protocol/channels/direction/size")


@dataclass(frozen=True, slots=True)
class FitRecord:
    case_id: str
    settings_sha256: str
    raw_sha256: str
    source: str
    component: str
    scope: str
    direction: str


@dataclass(frozen=True, slots=True)
class CalibrationBundle:
    profile: Profile
    target: Target | None
    operators: Mapping[OperatorKey, OperatorValue]
    fit_records: tuple[FitRecord, ...]
    measured_sha256: str | None
    missing_service: tuple[str, ...]

    def evidence(self):
        """All fields canonical and portable; no local path or current wall time."""
        hixl_raw = files("superpod_sim.params").joinpath("hixl-1033.yaml").read_bytes()
        return {
            "schema_version": 1,
            "profile": self.profile.name,
            "mode": self.profile.mode,
            "calibrated": self.profile.calibrated,
            "claim": ("exact supplied input scope only; not holdout validation"
                      if self.profile.calibrated else "UNCALIBRATED_EXPLORATION"),
            "target": asdict(self.target) if self.target else None,
            "public_seed": {
                "provenance": PUBLIC_SEED, "source": HIXL_SOURCE, "source_version": HIXL_COMMIT,
                "data_sha256": sha256(hixl_raw).hexdigest(), "scope": HIXL_SCOPE, "unit": "batch_B/s",
                "usable_for_copy_latency": False,
            },
            "operator_fallback": {
                "provenance": FITTED_FALLBACK,
                "algorithm": "fixed_ns + max(cube,vector,directional HBM,shared HBM); synthetic work",
                "vidur_gpu_fit_error_transferred": False,
                "enabled": not self.profile.calibrated,
            },
            "measured_sha256": self.measured_sha256,
            "fit_case_ids": sorted({r.case_id for r in self.fit_records}),
            "fit_settings_sha256": sorted({r.settings_sha256 for r in self.fit_records}),
            "fit_records": [asdict(r) for r in self.fit_records],
            "missing_service": list(self.missing_service),
        }

    def operator(self, key: OperatorKey, *, fallback: OperatorWork | None = None):
        if type(key) is not OperatorKey:
            raise CalibrationError("an exact operator key is required")
        if key in self.operators:
            return self.operators[key]
        if self.profile.calibrated or type(fallback) is not OperatorWork:
            raise CalibrationError(f"missing exact measured operator point: {key!r}")
        # Explore-only Vidur-style op service estimate with an explicitly
        # supplied work vector. This is not a transfer or a fitted GPU error bound.
        tasks = (
            ("cube_service_rate", fallback.cube_flops, "FLOP/s"),
            ("vector_service_rate", fallback.vector_flops, "FLOP/s"),
            ("hbm_read_rate", fallback.hbm_read_bytes, "B/s"),
            ("hbm_write_rate", fallback.hbm_write_bytes, "B/s"),
            ("hbm_shared_rate", fallback.hbm_read_bytes + fallback.hbm_write_bytes, "B/s"),
        )

        def cost(estimate):
            durations = []
            for name, work, unit in tasks:
                item = self.profile.parameters[name]
                if estimate is None:
                    rate = item.service(unit)
                else:
                    rate = max(1, int(item.bounds[estimate])) if item.bounds else item.service(unit)
                durations.append((work * 10**9 + rate - 1) // rate)
            return fallback.fixed_ns + max(durations)

        return OperatorValue(cost(None), (cost(1), cost(0)), FITTED_FALLBACK)


def _exact_dataclass(cls, obj):
    if not isinstance(obj, dict) or set(obj) != {f.name for f in fields(cls)}:
        raise CalibrationError(f"exact {cls.__name__} fields required")
    return cls(**obj)


def _read_device_data(path, target, base):
    doc, digest = _decode(path)
    if (not isinstance(doc, dict) or set(doc) != {"schema_version", "origin", "target", "fit"}
            or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or doc["origin"] != DEVICE_MEASURED or not isinstance(doc["fit"], list)
            or not doc["fit"]):
        raise CalibrationError("provide a nonempty schema v1 device-measured fit dataset")
    if _exact_dataclass(Target, doc["target"]) != target:
        raise CalibrationError("measurement target does not exactly match requested deployment")
    overrides, operators, fit = {}, {}, []
    ids = set()
    for row in doc["fit"]:
        common = {"kind", "case_id", "settings", "source", "raw_sha256", "unit",
                  "scope", "direction", "value"}
        if not isinstance(row, dict):
            raise CalibrationError("fit record must be a JSON object")
        ext = {"name"} if row.get("kind") == "service" else {"key"} if row.get("kind") == "operator" else set()
        if not ext or set(row) != common | ext or any(
            not _text(row[k]) for k in ("case_id", "source", "raw_sha256", "unit", "scope", "direction")
        ) or not isinstance(row["settings"], dict) or not row["settings"]:
            raise CalibrationError("fit record lacks exact source/scope/units/direction or settings")
        if (row["case_id"] in ids or not _SHA256.fullmatch(row["raw_sha256"])
                or row["source"] in {HIXL_SOURCE, HIXL_COMMIT}):
            raise CalibrationError("duplicate case, malformed raw digest, or HIXL misdeclared as device data")
        ids.add(row["case_id"])
        cfg_hash = settings_sha256(row["settings"])
        if row["kind"] == "service":
            n = row["name"]
            if not _text(n) or n not in base.parameters or n in overrides:
                raise CalibrationError(f"unknown/reference-only/duplicate service {n!r}")
            item = base.parameters[n]
            if (item.label in {Label.SPEC_PEAK, Label.UNSUPPORTED, Label.UNKNOWN}
                    or item.unit not in SERVICE_UNITS or row["unit"] != item.unit
                    or row["scope"] != item.scope or row["direction"] != item.direction
                    or not _int(row["value"], 1 if item.unit in {"B/s", "FLOP/s"} else 0)):
                raise CalibrationError(f"unit/scope/direction/value/provenance mismatch for {n}")
            overrides[n] = Evidence(row["value"], item.unit, item.scope, item.direction, row["source"],
                                    row["raw_sha256"], "device-input", Label.MEASURED)
        else:
            key = _exact_dataclass(OperatorKey, row["key"])
            if (key in operators or row["unit"] != "ns" or row["scope"] != "operator_single_invocation"
                    or row["direction"] != "n/a" or not _int(row["value"], 1)):
                raise CalibrationError("operator curve requires one ns point per exact invocation key")
            # Endpoint would usually supply many raw trials. A single submitted
            # point carries no confidence interval; equal bounds mark a point, not a CI.
            operators[key] = OperatorValue(row["value"], (row["value"], row["value"]),
                                           DEVICE_MEASURED, row["case_id"])
            n = "operator:" + settings_sha256(asdict(key))
        fit.append(FitRecord(row["case_id"], cfg_hash, row["raw_sha256"],
                             row["source"], n, row["scope"], row["direction"]))
    return overrides, operators, tuple(sorted(fit, key=lambda r: r.case_id)), digest


def load_calibration(profile="atlas950-64", *, mode="explore", measured_path=None,
                     target: Target | None = None, required_operators=()):
    """Load exact device data or explore priors; never silently downshift.

    Measured source JSON documents must be user-supplied. Admission verifies
    consistency and provenance identity, not physical truth, raw logs or an
    independent holdout. For calibrated serving, pass every operator key the run
    intends to use; future arbitrary lookup also fails closed if absent.
    """
    if mode not in {"explore", "calibrated"}:
        raise CalibrationError("mode must be explore or calibrated")
    if target is not None and (type(target) is not Target or target.profile != profile):
        raise CalibrationError("deployment target does not match the requested profile")
    base = load_profile(profile, mode="explore")
    overrides, operators, fit, digest = {}, {}, (), None
    if measured_path is not None:
        if target is None:
            raise CalibrationError("an independent exact target is mandatory for supplied device data")
        overrides, operators, fit, digest = _read_device_data(measured_path, target, base)
    params = dict(base.parameters) | overrides
    missing = tuple(sorted(n for n, item in params.items()
                           if item.unit in SERVICE_UNITS and n not in overrides))
    required_operators = tuple(required_operators)
    if any(type(key) is not OperatorKey for key in required_operators):
        raise CalibrationError("required operators must be exact OperatorKey records")
    uncovered = [key for key in required_operators if key not in operators]
    if mode == "calibrated" and (missing or not operators or uncovered):
        detail = ", ".join(missing) or "none"
        raise CalibrationError(f"calibrated needs exact measured data; missing service: {detail}; "
                               f"missing operator points: {len(uncovered) if uncovered else int(not operators)}")

    def serialize(row):
        doc = asdict(row)
        if doc["bounds"] is None:
            del doc["bounds"]
        return doc

    document = {
        "schema_version": 1, "profile": base.name, "mode": mode,
        "parameters": {n: serialize(row) for n, row in params.items()},
        "reference_limits": {n: serialize(row) for n, row in base.reference_limits.items()},
    }
    return CalibrationBundle(parse_profile(document), target, MappingProxyType(operators),
                             fit, digest, missing)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="atlas950-64")
    parser.add_argument("--mode", choices=("explore", "calibrated"), default="explore")
    parser.add_argument("--measured", type=Path, help="device fit input JSON")
    parser.add_argument("--target", type=Path, help="independent exact target JSON")
    args = parser.parse_args(argv)
    try:
        target = _exact_dataclass(Target, _decode(args.target)[0]) if args.target else None
        result = load_calibration(args.profile, mode=args.mode, measured_path=args.measured, target=target)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result.evidence(), ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
