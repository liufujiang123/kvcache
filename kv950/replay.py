"""Deterministic synthetic counterexamples, not model or hardware benchmarks."""
from dataclasses import dataclass
from math import isfinite
import json

from .allocator import ElasticAllocator
from .topology import Route, plan_restore


@dataclass(frozen=True)
class RestoreCandidate:
    """Already-consistent prefix; never pass an incomplete bundle."""
    boundary: int
    exposed_restore_us: float
    suffix_prefill_us: float

    @property
    def total_us(self):
        return self.exposed_restore_us + self.suffix_prefill_us


def choose(candidates):
    """Within valid candidates, pick least predicted time, then less movement."""
    options = tuple(candidates)
    if not options or any(
        type(c.boundary) is not int or c.boundary < 0
        or any(not isfinite(v) or v < 0 for v in (c.exposed_restore_us, c.suffix_prefill_us))
        for c in options
    ):
        raise ValueError("need nonnegative finite costs for valid candidates")
    return min(options, key=lambda c: (c.total_us, c.exposed_restore_us, -c.boundary))


def page_pressure():
    kib = 1024
    pool = ElasticAllocator(384*kib, {"kv": 64*kib, "state": 96*kib, "index": 64*kib})
    pool.allocate("kv")
    state = pool.allocate("state")
    pool.pin(state.id)
    pool.free(state.id)
    before = pool.stats()
    blocked = False
    try:
        pool.allocate("index")
    except MemoryError:
        blocked = True
    pool.unpin(state.id)
    reused = pool.allocate("index")
    return {"payload_before": before["payload_bytes"],
            "stranded_before": before["page_slack_bytes"],
            "blocked_while_pinned": blocked,
            "same_page_after_unpin": reused.offset == state.offset}


def restore_sweep():
    kib = 1024
    rows = []
    for queue in (0, 25, 90):
        path = Route("remote", "hbm", "synthetic", 9, 12, validated=True, queue_us=queue)
        transfer = plan_restore([path], "remote", "hbm", 384*kib,
                                lead_us=8, recompute_us=None)
        values = [RestoreCandidate(0, 0, 120), RestoreCandidate(4096, 0, 44),
                  RestoreCandidate(6912, transfer.exposed_us, 6)]
        longest = max(values, key=lambda c: c.boundary)
        chosen = choose(values)
        rows.append({"remote_queue_us": queue, "chosen_boundary": chosen.boundary,
                     "longest_boundary": longest.boundary,
                     "chosen_modeled_us": round(chosen.total_us, 3),
                     "longest_modeled_us": round(longest.total_us, 3)})
    return rows


if __name__ == "__main__":
    print(json.dumps({"synthetic": True, "page_pressure": page_pressure(),
                      "restore_sweep": restore_sweep()}, indent=2))
