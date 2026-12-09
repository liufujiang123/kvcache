"""Immutable as-of-now observations; concrete request/state issuers come later."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from math import ceil

from ..frozen import views as v


TIERS = {"L0_bare": v.L0Bare, "L1_state": v.L1State, "L2_traffic": v.L2Traffic,
         "L3_full": v.L3Full}


def _records(rows, cls):
    projected = tuple(rows)
    if any(type(row) is not cls for row in projected):
        raise TypeError(f"expected exact authorized value type {cls.__name__}")
    return projected


def project(sim, tier, *, generation, window_ns, pools=(), slots=(), page_bytes=4096,
            inflight_resources=(), traffic_resources=(), hbm_devices=(), numa=(),
            state=(), refs=(), checkpoints=(), completed_reuse=(),
            ready_prefixes=(), instances=(), slo=()):
    cls = TIERS[tier]
    now = sim.now_ns
    if (type(window_ns) is not int or type(page_bytes) is not int or min(window_ns, page_bytes) < 1
            or window_ns > sim.record.telemetry_window_ns):
        raise ValueError("invalid observation window or page size")
    window = v.Window(max(0, now - window_ns), now)

    def seen(value):
        return v.Observed(window, generation, value)

    memory = [sim.resources.memory[p] for p in sorted(set(pools))]
    scope = frozenset(inflight_resources)
    transfers = [flow for flow in sim.stream.active.values() if flow.kind != "operator"]
    inflight = sum(ceil(flow.remaining_at(now)) for flow in transfers
                   if any(name in scope for name, _ in flow.demand))
    free = sum(max(0, hi // page_bytes - ceil(Fraction(lo, page_bytes)))
               for pool in memory for lo, hi in pool.holes())
    data = dict(occupied_bytes=seen(sum(pool.used for pool in memory)), free_pages=seen(free),
                inflight_bytes=seen(inflight), generation=generation,
                queued_count=seen(sum(sim.resources.slots[n].queued for n in set(slots))))
    if cls is v.L0Bare:
        return cls(**data)
    data.update(state_occupancy=seen(_records(state, v.StateOccupancy)),
                refcount_summary=seen(_records(refs, v.RefcountBin)),
                checkpoint_positions=seen(_records(checkpoints, v.CheckpointBin)),
                reuse_distance_histogram=seen(_records(completed_reuse, v.ReuseDistanceBin)))
    if cls is v.L1State:
        return cls(**data)

    scope = frozenset(traffic_resources)
    band = sim.resources.bandwidth
    traffic = defaultdict(int)
    for flow in transfers:
        situated = {(band[n].plane, band[n].direction) for n, _ in flow.demand
                    if n in scope and band[n].plane is not None}
        for direction in situated:
            traffic[direction] += ceil(flow.remaining_at(now))
    bytes_sample, hbm_time, share_time = defaultdict(Fraction), defaultdict(int), defaultdict(int)

    def sample(resource, start, stop, amount, shared):
        overlap = max(0, min(now, stop) - max(window.start_ns, start))
        if overlap:
            bytes_sample[resource] += Fraction(amount * overlap, stop - start)
            hbm_time[resource] += overlap
            if shared:
                share_time[resource] += overlap

    for n in sorted(scope):
        for segment in sim.record.telemetry.get(n, ()):
            sample(n, *segment)
    # Still-active intervals are observed without committing a ledger entry.
    for flow in sim.stream.active.values():
        delta = flow.remaining - flow.remaining_at(now)
        if delta:
            for n, coeff in flow.demand:
                if n in scope:
                    sample(n, flow.updated, now, coeff * delta, n in flow.sharing)
    elapsed = max(1, window.end_ns - window.start_ns)
    links = tuple(v.LinkBandwidth(n, float(min(band[n].capacity_Bps, b * 10**9 / elapsed)))
                  for n, b in sorted(bytes_sample.items()) if band[n].plane is not None)
    devices = defaultdict(dict)
    for resource, device in sorted(hbm_devices):
        if resource in hbm_time and band[resource].direction in {"read", "write"}:
            devices[device][band[resource].direction] = share_time[resource] / hbm_time[resource]
    data.update(link_bandwidth=seen(links),
                traffic_by_plane_direction=seen(tuple(v.TrafficBucket(*pos, b)
                                                     for pos, b in sorted(traffic.items()))),
                hbm_contention=seen(tuple(v.HBMContention(d, view.get("read", 0.), view.get("write", 0.))
                                          for d, view in sorted(devices.items()))),
                numa_ownership=seen(_records(numa, v.NUMAOwnership)))
    if cls is v.L2Traffic:
        return cls(**data)
    data.update(global_prefix_index=seen(_records(ready_prefixes, v.PrefixStatus)),
                pd_instance_load=seen(_records(instances, v.InstanceLoad)),
                slo_slack=seen(_records(slo, v.SLOSlack)))
    return cls(**data)
