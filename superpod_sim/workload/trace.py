"""Private, fixed open-loop input and its narrow frozen policy projection."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterable, TypeAlias

from superpod_sim.frozen.engine_api import ArrivedRequest

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/+~-]{0,127}\Z")
_SIGNATURE = re.compile(r"[0-9a-f]{64}\Z")


def _identifier(value: object) -> bool:
    return type(value) is str and _IDENTIFIER.fullmatch(value) is not None


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


@dataclass(frozen=True, slots=True)
class RequestSLO:
    """Per-request first-token and per-output-token latency targets, in ns."""

    ttft_ns: int
    tpot_ns: int

    def __post_init__(self) -> None:
        if not all(_integer(value, 1) for value in (self.ttft_ns, self.tpot_ns)):
            raise ValueError("SLO targets must be positive integer nanoseconds")


@dataclass(frozen=True, slots=True)
class RequestTrace:
    """Trusted replay row. Never pass a row, or a whole trace, to a policy.

    Prefix signatures are opaque equivalence IDs rather than text or token IDs.
    A session branch is a label, not a dependency on simulated completion.
    """

    request_id: str
    session_id: str
    arrival_ns: int
    model_version: str
    prefix_signature: str
    branch_id: str
    input_tokens: int
    output_tokens: int
    prefill_instance: str
    decode_instance: str
    slo: RequestSLO
    tags: tuple[str, ...] = ()
    parent_branch_id: str | None = None
    prefix_tokens: int | None = None
    sharing_domain: str = "default"

    def __post_init__(self) -> None:
        ids = (
            self.request_id, self.session_id, self.model_version,
            self.prefix_signature, self.branch_id, self.prefill_instance,
            self.decode_instance, self.sharing_domain,
        )
        if not all(_identifier(value) for value in ids):
            raise ValueError("IDs must be bounded ASCII labels, not raw text")
        if self.parent_branch_id is not None and (
            not _identifier(self.parent_branch_id) or self.parent_branch_id == self.branch_id
        ):
            raise ValueError("parent branch must be an opaque label distinct from branch")
        if not _integer(self.arrival_ns):
            raise ValueError("arrival must be a nonnegative integer ns")
        if not all(_integer(value, 1) for value in (self.input_tokens, self.output_tokens)):
            raise ValueError("input/output lengths must be positive integer token counts")
        if self.prefix_tokens is not None and (
            not _integer(self.prefix_tokens) or self.prefix_tokens > self.input_tokens
        ):
            raise ValueError("prefix token count must be within the current input")
        if type(self.slo) is not RequestSLO:
            raise TypeError("slo must be a RequestSLO")
        if type(self.tags) is not tuple or not all(_identifier(tag) for tag in self.tags):
            raise ValueError("tags must be a tuple of opaque labels")
        if len(set(self.tags)) != len(self.tags):
            raise ValueError("duplicate workload tag")

    def arrived(self, now_ns: int) -> ArrivedRequest:
        """Return exactly the signed policy shape; deny any future arrival."""
        if not _integer(now_ns) or now_ns < self.arrival_ns:
            raise ValueError("request has not arrived at this simulation tick")
        return ArrivedRequest(self.request_id, self.arrival_ns, self.input_tokens)


def _validate_open_loop(rows: object) -> None:
    if type(rows) is not tuple or not all(type(row) is RequestTrace for row in rows):
        raise TypeError("open-loop replay requires an immutable tuple of RequestTrace rows")
    ids: set[str] = set()
    previous = -1
    for row in rows:
        if row.arrival_ns < previous:
            raise ValueError("open-loop rows must be ordered by arrival, with stable input tie order")
        if row.request_id in ids:
            raise ValueError("duplicate request ID")
        ids.add(row.request_id)
        previous = row.arrival_ns


@dataclass(frozen=True, slots=True)
class SyntheticTrace:
    requests: tuple[RequestTrace, ...]
    seed: int = 0

    def __post_init__(self) -> None:
        _validate_open_loop(self.requests)
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")


@dataclass(frozen=True, slots=True)
class RealTrace:
    requests: tuple[RequestTrace, ...]

    def __post_init__(self) -> None:
        _validate_open_loop(self.requests)
        if any(not _SIGNATURE.fullmatch(row.prefix_signature) for row in self.requests):
            raise ValueError("real trace must use opaque, pre-anonymized prefix digests")


OpenLoopTrace: TypeAlias = RealTrace | SyntheticTrace


def trace_source(trace: OpenLoopTrace) -> str:
    """Use this source discriminator to label metrics, never pool both types."""
    if type(trace) is RealTrace:
        return "real"
    if type(trace) is SyntheticTrace:
        return "synthetic"
    raise TypeError("expected a RealTrace or SyntheticTrace")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def read_real_jsonl(lines: Iterable[str]) -> RealTrace:
    """Load pre-anonymized, ordered JSONL; unknown fields are rejected.

    This is a schema check, not a deidentification pipeline. The collector
    must replace private IDs with aliases and compute keyed prefix digests
    outside the simulator. Error messages intentionally omit row contents.
    """
    column_names = {field.name for field in fields(RequestTrace)}
    rows = []
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_unique_object)
            if not isinstance(row, dict) or row.keys() - column_names:
                raise ValueError("unknown trace fields")
            slo = row.get("slo")
            if not isinstance(slo, dict) or slo.keys() != {"ttft_ns", "tpot_ns"}:
                raise ValueError("invalid SLO fields")
            row["slo"] = RequestSLO(**slo)
            if "tags" in row:
                if not isinstance(row["tags"], list):
                    raise ValueError("tags must be a JSON array")
                row["tags"] = tuple(row["tags"])
            rows.append(RequestTrace(**row))
        except (TypeError, ValueError):
            raise ValueError(f"invalid anonymized trace row at line {line_no}") from None
    return RealTrace(tuple(rows))


def load_real_trace(path: str | Path) -> RealTrace:
    with Path(path).open(encoding="utf-8") as handle:
        return read_real_jsonl(handle)
