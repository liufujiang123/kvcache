"""Independent log replay and minimal readiness/identity guards for P1."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction


def assert_byte_conservation(sim):
    assert dict(sim.stream.ledger) == dict(sim.record.resource_bytes)
    if not sim.record.keep_events:
        return  # Full independent record replay requires canonical logging.
    metadata, end = {}, {}
    intervals = defaultdict(dict)
    resource_sum, payload_sum = defaultdict(Fraction), defaultdict(Fraction)
    usage_changes = defaultdict(lambda: defaultdict(Fraction))
    online_changes = defaultdict(dict)
    for row in sim.record.events:
        kind = row["event"]
        if kind == "flow_start":
            assert row["flow"] not in metadata
            metadata[row["flow"]] = (row["bytes"], dict(row["demand"]), row["tick_ns"])
        elif kind == "wire":
            assert row["bytes"] > 0 and row["start_ns"] < row["tick_ns"]
            key = row["flow"], row["start_ns"], row["tick_ns"]
            assert row["resource"] not in intervals[key], "duplicate debit"
            intervals[key][row["resource"]] = row["bytes"]
            res = row["resource"]
            resource_sum[res] += row["bytes"]
            rate = Fraction(row["bytes"],row["tick_ns"] - row["start_ns"])
            usage_changes[res][row["start_ns"]] += rate
            usage_changes[res][row["tick_ns"]] -= rate
        elif kind == "bandwidth_availability":
            online_changes[row["resource"]][row["tick_ns"]] = row["available"]
        elif kind in {"flow_completed", "flow_cancelled"}:
            end[row["flow"]] = (kind, row["bytes"], row["tick_ns"])
    assert resource_sum == sim.record.resource_bytes
    for res, changes in usage_changes.items():
        online, used = True, Fraction(0)
        cap = Fraction(sim.resources.bandwidth[res].capacity_Bps, 10**9)
        flags = online_changes[res]
        for tick in sorted(changes.keys() | flags.keys()):
            used += changes.get(tick, 0)
            online = flags.get(tick, online)
            assert 0 <= used <= (cap if online else 0), f"service exceeds capacity: {res}@{tick}"
        assert used == 0
    for (name, start, tick), entries in intervals.items():
        size, expected, launch = metadata[name]
        assert entries.keys() == expected.keys()
        assert launch <= start < tick and (name not in end or tick <= end[name][2])
        ratios = {Fraction(entries[r], expected[r]) for r in entries}
        assert len(ratios) == 1, "each resource must observe the same coefficient-normalized payload"
        payload_sum[name] += ratios.pop()
        assert payload_sum[name] <= size
    for f, (size, _, _) in metadata.items():
        if f in end:
            status, transferred, _ = end[f]
            assert payload_sum[f] == transferred
            if status == "flow_completed":
                assert transferred == size
        else:
            assert payload_sum[f] + sim.stream.active[f].remaining == size


def assert_ready(sim, required):
    for h in required:
        c = sim.transfers.copies[h]
        assert c.completed_ns is not None and c.published, "decode requires completed, published state"


class GenerationGuard:
    """Minimal monotonic identity guard; TruthState owns production leases."""

    def __init__(self):
        self.generations = {}
        self.retired = set()

    def advance(self, identity, generation):
        prev = self.generations.get(identity, -1)
        if type(generation) is not int or generation <= prev or (identity, prev) in self.retired:
            raise ValueError("generation must increase and identity must not be retired")
        self.generations[identity] = generation

    def matches(self, identity, generation):
        return self.generations.get(identity) == generation and (identity, generation) not in self.retired

    def tombstone(self, identity, generation):
        if not self.matches(identity, generation):
            raise ValueError("cannot retire a stale generation")
        self.retired.add((identity, generation))
