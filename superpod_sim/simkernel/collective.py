"""Deterministic equivalent EP all-to-all and TP ring schedules via CopyAsync."""
from __future__ import annotations

from dataclasses import dataclass

from ..frozen.engine_api import CopyPlan, Phase


@dataclass(frozen=True, slots=True)
class Edge:
    src: str
    dst: str
    shard: int
    bytes: int


def _validate(ranks, byte_count):
    ranks = tuple(ranks)
    if len(ranks) < 2 or len(set(ranks)) != len(ranks):
        raise ValueError("at least two distinct ranks are required")
    if type(byte_count) is not int or byte_count < 1:
        raise ValueError("collective byte count must be a positive integer")
    return ranks


def all_to_all_rounds(ranks, shard_bytes):
    ranks = _validate(ranks, shard_bytes)
    n = len(ranks)
    return tuple(tuple(Edge(src, ranks[(i + step) % n], (i + step) % n, shard_bytes)
                       for i, src in enumerate(ranks)) for step in range(1, n))


def all_reduce_rounds(ranks, total_bytes):
    ranks = _validate(ranks, total_bytes)
    n = len(ranks)
    if total_bytes < n:
        raise ValueError("ring shards must be nonempty")
    size, extra = divmod(total_bytes, n)
    return tuple(tuple(
        Edge(src, ranks[(i + 1) % n], shard, size + int(shard < extra))
        for i, src in enumerate(ranks)
        for shard in [(i - step + offset) % n]
    ) for offset in (0, 1) for step in range(n - 1))


def submit(sim, collective_id, rounds, select_route, *, complete=None, failed=None):
    """A round begins only after all previous ranks complete successfully."""
    rounds = tuple(tuple(edges) for edges in rounds)
    if not rounds or not all(rounds):
        raise ValueError("collective has empty rounds")
    # Pure selectable tokens, never unvalidated engine paths.
    plans = [tuple((edge, CopyPlan(edge.src, edge.dst, edge.bytes, 0, (), *select_route(edge.src, edge.dst)))
                   for edge in edges) for edges in rounds]
    stopped = False

    def fail(tick, reason):
        nonlocal stopped
        if not stopped:
            stopped = True
            sim.record.emit(tick, "collective_failed", collective=collective_id, reason=reason)
            if failed is not None:
                failed(tick, reason)

    def start(i):
        pending = len(plans[i])
        def finished(status, tick):
            nonlocal pending
            if status != "completed":
                fail(tick, status)
            if stopped:
                return
            pending -= 1
            if not pending:
                if i + 1 == len(plans):
                    sim.record.emit(tick, "collective_complete", collective=collective_id)
                    if complete is not None:
                        complete(tick)
                else:
                    sim.soon(Phase.ADMISSION, lambda: start(i + 1))
        for edge, plan in plans[i]:
            try:
                h = sim.CopyAsync(plan)
            except ValueError as error:
                fail(sim.now_ns, str(error))
                break
            sim.record.emit(sim.now_ns, "collective_edge", collective=collective_id, round=i,
                            src=edge.src, dst=edge.dst, shard=edge.shard, copy=h, bytes=edge.bytes)
            sim.when_copy_terminal(h, finished)

    sim.soon(Phase.ADMISSION, lambda: start(0))
