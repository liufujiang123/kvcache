"""Canonical event records, flow/resource debit and virtual CPU accounting."""
from __future__ import annotations

from collections import defaultdict, deque
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def _encode(v):
    if isinstance(v, Fraction):
        return v.numerator if v.denominator == 1 else [v.numerator, v.denominator]
    if isinstance(v, dict):
        return {key: _encode(item) for key, item in v.items()}
    if isinstance(v, (tuple, list)):
        return [_encode(item) for item in v]
    return v


def _json(v):
    return json.dumps(_encode(v), sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


class Recorder:
    def __init__(self, seed, config, keep_events):
        self.seed, self.keep_events = seed, keep_events
        self.config = json.loads(_json(config or {}))
        self.config_hash = sha256(_json(self.config).encode()).hexdigest()
        self.events = []
        self.telemetry_window_ns = 10**9
        self.telemetry = defaultdict(deque)
        self.resource_bytes = defaultdict(int)
        self.resource_traffic = defaultdict(int)
        self.requests = defaultdict(list)
        self.cpu_ns_by_kind = defaultdict(int)
        self.emit(0, "config", seed=seed, config=self.config, hash=self.config_hash)

    def emit(self, tick_ns, event, **payload):
        if self.keep_events:
            self.events.append({"tick_ns": tick_ns, "event": event, **payload})

    def service(self, tick, flow, res, amount, kind, band, start, shared):
        history = self.telemetry[res]
        while history and history[0][1] <= tick - self.telemetry_window_ns:
            history.popleft()
        history.append((start, tick, amount, shared))
        self.resource_bytes[res] += amount
        self.resource_traffic[res, kind, band.direction, band.plane] += amount
        self.emit(tick, "wire", flow=flow, resource=res, bytes=amount, kind=kind,
                  start_ns=start, shared=shared, direction=band.direction, plane=band.plane)

    def wait(self, tick, request, label, since, resources):
        if request is not None:
            row = dict(stage=label, wait_ns=tick - since, resources=tuple(resources))
            self.requests[request].append(row)
            self.emit(tick, "wait", request=request, **row)

    def events_bytes(self):
        return "".join(_json(row) + "\n" for row in self.events).encode()

    def events_hash(self):
        return sha256(self.events_bytes()).hexdigest()

    def write(self, directory):
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        dest.joinpath("events.jsonl").write_bytes(self.events_bytes())
        metrics = dict(
            resource_bytes=dict(self.resource_bytes),
            resource_traffic=[
                dict(resource=r, kind=k, direction=d, plane=p, bytes=b)
                for (r, k, d, p), b in sorted(self.resource_traffic.items(), key=lambda it: repr(it[0]))
            ],
            requests=dict(self.requests), cpu_ns_by_kind=dict(self.cpu_ns_by_kind),
        )
        snapshot = dict(seed=self.seed, config=self.config, sha256=self.config_hash)
        for name, data in (("metrics.json", metrics), ("config.json", snapshot)):
            dest.joinpath(name).write_text(_json(data) + "\n", encoding="utf-8")
