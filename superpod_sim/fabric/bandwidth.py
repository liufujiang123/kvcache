"""Provenance-gated rates and public HIXL batch-throughput calibration seeds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from math import isfinite
from statistics import median
import re
from types import MappingProxyType
from typing import Any, Mapping

import yaml


class Label(StrEnum):
    SPEC_PEAK = "SPEC_PEAK"
    MEASURED = "MEASURED"
    ASSUMED = "ASSUMED"
    UNSUPPORTED = "UNSUPPORTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class Evidence:
    value: Any
    unit: str
    scope: str
    direction: str
    source: str
    source_version: str
    confidence: str
    label: Label
    bounds: tuple[float, float] | None = None

    @classmethod
    def parse(cls, row: Mapping[str, Any]) -> Evidence:
        fields = ("unit", "scope", "direction", "source", "source_version", "confidence")
        if not isinstance(row, dict) or "value" not in row or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in fields
        ):
            raise ValueError("parameter must provide value, units, scope, direction and source evidence")
        label, value = Label(row.get("label")), row["value"]
        lo_hi = row.get("bounds")
        if lo_hi is not None:
            if (not isinstance(lo_hi, (list, tuple)) or len(lo_hi) != 2
                    or any(type(n) not in (int, float) or not isfinite(n) for n in lo_hi)
                    or not 0 <= lo_hi[0] <= lo_hi[1] or type(value) not in (int, float)
                    or not lo_hi[0] <= value <= lo_hi[1]):
                raise ValueError("invalid parameter bounds")
            lo_hi = tuple(lo_hi)
        return cls(value, *(row[key] for key in fields), label, lo_hi)

    def service(self, unit: str, *, calibrated: bool = False, allow_zero: bool = False) -> int:
        if self.label is not Label.MEASURED and (calibrated or self.label is not Label.ASSUMED):
            raise ValueError(f"{self.label} not usable as effective {unit}")
        if unit not in ("B/s", "FLOP/s", "ns", "ns/token") or self.unit != unit:
            raise ValueError(f"{self.unit} is not an effective {unit} service unit")
        if type(self.value) is not int or self.value < (0 if allow_zero else 1):
            raise ValueError("service values must be integer and nonnegative (rates positive)")
        return self.value


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    mode: str
    parameters: Mapping[str, Evidence]
    reference_limits: Mapping[str, Evidence]

    def val(self, key: str, default: Any = None) -> Any:
        item = self.parameters.get(key)
        return item.value if item is not None else default

    @property
    def calibrated(self) -> bool:
        return self.mode == "calibrated"

    def rate(self, key: str) -> int:
        return self.parameters[key].service("B/s", calibrated=self.calibrated)

    def latency(self, key: str) -> int:
        return self.parameters[key].service("ns", calibrated=self.calibrated, allow_zero=True)


PROFILE_FILES = MappingProxyType({
    "lab-4": "lab4.yaml",
    **{s: s + ".yaml" for s in ("atlas950-64", "atlas950-1024-modelarts",
                                "atlas950-1024-product", "multi-superpod", "gpu-reference")},
})
RATES = (
    "ddr_read_rate", "ddr_write_rate", "ddr_shared_rate", "hbm_read_rate", "hbm_write_rate",
    "hbm_shared_rate", "numa_bridge_rate", "host_device_path_rate", "ub_port_payload_rate",
    "ub_endpoint_injection_rate", "ub_endpoint_ejection_rate", "ub_switch_egress_rate",
)
LATENCIES = ("numa_bridge_latency", "host_device_path_latency", "ub_port_latency", "dma_setup_latency",
             "cpu_launch_ns", "cpu_completion_ns", "cpu_batch_setup_ns", "cpu_registration_ns")
FLAGS = (
    "local_copy_enabled", "registered_async_copy_enabled", "device_initiated_copy_enabled",
    "mapped_remote_load_store_enabled", "staged_copy_enabled", "remote_ddr_access_enabled",
    "cross_superpod_roce_enabled", "nvme_backing_enabled",
)


def parse_profile(document: Mapping[str, Any], *, mode: str | None = None) -> Profile:
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("unknown profile schema version")
    profile_name = document.get("profile")
    if profile_name not in PROFILE_FILES:
        raise ValueError(f"unknown topology profile {profile_name!r}")
    mode = document.get("mode") if mode is None else mode
    if mode not in ("explore", "calibrated"):
        raise ValueError("mode must be explore or calibrated")
    params = {key: Evidence.parse(value) for key, value in document["parameters"].items()}
    peaks = {key: Evidence.parse(value) for key, value in document.get("reference_limits", {}).items()}
    if params.keys() & peaks.keys():
        raise ValueError("a parameter cannot also be reference-only; no implicit peak fallback")
    profile = Profile(profile_name, mode, MappingProxyType(params), MappingProxyType(peaks))
    try:
        for key in RATES + tuple(k for k in ("ub_uplink_payload_rate", "roce_uplink_rate") if k in params):
            profile.rate(key)
        for key in LATENCIES + tuple(k for k in ("ub_uplink_latency", "roce_uplink_latency") if k in params):
            profile.latency(key)
        for key in ("cube_service_rate", "vector_service_rate"):
            params[key].service("FLOP/s", calibrated=profile.calibrated)
        params["cpu_tokenize_ns_per_token"].service("ns/token", calibrated=profile.calibrated, allow_zero=True)
        for key, item in params.items():
            if (profile_name != "lab-4" and item.label is Label.ASSUMED and
                    item.unit in ("B/s", "FLOP/s", "ns", "ns/token") and item.bounds is None):
                raise ValueError(f"{key} needs a bounded effective-service assumption")
        for key in FLAGS:
            item = params[key]
            if item.unit != "bool" or type(item.value) is not bool or item.value and item.label not in {
                Label.MEASURED, Label.ASSUMED,
            }:
                raise ValueError(f"{key} must be a supported, explicit boolean")
        for key in ("npu_count", "cpu_numa_domain_count", "ub_plane_count", "cpu_cores_per_numa",
                    "cpu_scheduler_workers_per_numa", "cpu_submit_workers_per_numa",
                    "cpu_completion_workers_per_numa", "aicpu_slots_per_npu", "npu_stream_slots",
                    "dma_send_slots", "dma_receive_slots"):
            if params[key].unit != "count" or type(params[key].value) is not int or params[key].value < 1:
                raise ValueError(f"invalid positive count: {key}")
    except KeyError as exc:
        raise ValueError(f"missing required service datum {exc.args[0]}") from exc
    return profile


def _read(filename: str) -> dict:
    return yaml.safe_load(files("superpod_sim.params").joinpath(filename).read_text(encoding="utf-8"))


def load_profile(name: str = "lab-4", *, mode: str | None = None) -> Profile:
    try:
        filename = PROFILE_FILES[name]
    except KeyError as exc:
        raise ValueError(f"unknown topology profile {name!r}") from exc
    doc = _read(filename)
    if doc.get("profile") != name:
        raise ValueError(f"{filename}: expected profile {name!r}")
    return parse_profile(doc, mode=mode)


HIXL_COMMIT = "cd4c5e86f5ca5a654226b0a677eb07915540e03c"
HIXL_SOURCE = f"https://gitcode.com/cann/hixl/blob/{HIXL_COMMIT}/benchmarks/performance_en.md"
HIXL_DIRECTIONS = ("D2rD", "rD2D", "D2rH", "rH2D", "H2rH", "rH2H", "H2rD", "rD2H")
HIXL_SIZES = tuple(2 ** p for p in (14, 17, 19, 20, 22, 24, 26, 30))


@dataclass(frozen=True, slots=True)
class BatchFit:
    """Modeled amortized batch intercept and plateau, never individual startup latency."""
    fixed_amortized_ns: float
    saturated_Bps: float
    bend_bytes: int

    def throughput_Bps(self, block_bytes: int) -> float:
        if type(block_bytes) is not int or block_bytes <= 0:
            raise ValueError("block size must be a positive integer")
        if block_bytes >= self.bend_bytes:
            return self.saturated_Bps
        return block_bytes / (self.fixed_amortized_ns * 1e-9 + block_bytes / self.saturated_Bps)


@dataclass(frozen=True, slots=True)
class ThroughputCurve:
    protocol: str
    direction: str
    workers: int | None
    points_Bps: tuple[tuple[int, float], ...]
    scope: str
    source: str = HIXL_SOURCE

    @property
    def complete(self) -> bool:
        return tuple(n for n, _ in self.points_Bps) == HIXL_SIZES

    def fit(self) -> BatchFit:
        if not self.complete:
            raise ValueError("incomplete batch curve: use measured data or labeled sensitivity bounds")
        plateau = median(rate for _, rate in self.points_Bps[-3:])
        intercept = median(max(0., size / rate - size / plateau) for size, rate in self.points_Bps[:3])
        return BatchFit(intercept * 1e9, plateau, self.points_Bps[-3][0])


def parse_hixl(document: Mapping[str, Any]) -> tuple[ThroughputCurve, ...]:
    """Parse the pinned tables without pooling direction, protocol, or channel count."""
    if (document.get("source") != HIXL_SOURCE or document.get("source_version") != HIXL_COMMIT
            or document.get("unit") != "batch_GB/s" or tuple(document.get("directions", ())) != HIXL_DIRECTIONS):
        raise ValueError("invalid HIXL source, units, or direction order")
    result = []
    for key, rows in document["tables"].items():
        protocols = {"UB_RTP": ("UB_RTP", None), "UBOE-1": ("UBOE", 1), "UBOE-4": ("UBOE", 4)}
        if key not in protocols:
            raise ValueError("unknown HIXL table")
        protocol, workers = protocols[key]
        data: dict[str, dict[int, float]] = {}
        for label, row in rows.items():
            match = re.fullmatch(r"([1-9][0-9]*)([KMG])", label)
            if not match or len(row) != len(HIXL_DIRECTIONS):
                raise ValueError("invalid HIXL row shape")
            n = int(match[1]) << {"K": 10, "M": 20, "G": 30}[match[2]]
            if n not in HIXL_SIZES:
                raise ValueError("unexpected HIXL message size")
            for direction, value in zip(HIXL_DIRECTIONS, row, strict=True):
                if value is None:
                    continue
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError("invalid batch throughput")
                data.setdefault(direction, {})[n] = value * 1e9
        result += [ThroughputCurve(protocol, d, workers, tuple(sorted(points.items())), document["scope"])
                   for d, points in data.items()]
    return tuple(result)


def load_hixl_curves() -> tuple[ThroughputCurve, ...]:
    return parse_hixl(_read("hixl-1033.yaml"))


def hixl_direction_evidence(protocol: str, direction: str, *, workers: int | None = None) -> Evidence:
    if direction not in HIXL_DIRECTIONS:
        raise ValueError(f"unknown HIXL direction {direction!r}")
    curve = next((c for c in load_hixl_curves()
                  if (c.protocol, c.direction, c.workers) == (protocol, direction, workers) and c.complete), None)
    if curve is None:
        return Evidence(25_000_000_000, "batch_B/s", "unmeasured batch sensitivity prior", direction,
                        "P2 hypothetical interval; not hardware data", "P2 v0.1", "low", Label.ASSUMED,
                        (5_000_000_000, 50_000_000_000))
    return Evidence(round(curve.fit().saturated_Bps), "batch_B/s", curve.scope, direction,
                    HIXL_SOURCE, HIXL_COMMIT, "medium", Label.MEASURED)
