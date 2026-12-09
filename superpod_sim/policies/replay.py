"""P4 controlled 64-profile factorial replay using the signed P1 event engine."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.resources import files
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns

from ..frozen import engine_api as api
from ..frozen.views import PrefixStatus
from ..simkernel.invariants import assert_byte_conservation
from ..simkernel.kernel import SimKernel
from ..topology.generator import build_topology
from ..truthstate.store import StateKey, TruthState
from .contracts import Grant, LocalReadyEntry, ReclaimPlan, TransferEntry, TransferPlan
from .gateway import (Code, CopyIntent, FabricIssuer, LocalRecord, ProposalBroker, Scope,
                      global_ready, local_ready, policy_view, transfer_batch)


BASELINES = ("static", "dynamic", "lru", "scaleup")
MODE = api.CopyMode.REGISTERED_ASYNC
TOKENS = 96
COST_NS = 1_000
TRACE = tuple((f"r{i}", 150_000 + i * 3_000_000, 3) for i in range(4))
FULL_RANKS = 64
GROUP_SIZE = 4
BACKGROUND_BYTES = 128 * 1024**2
CONTEXT_BYTES = 8 * 1024**2
HOST_TRACE_BYTES = 2 * 1024**2


@dataclass(frozen=True, slots=True)
class Flags:
    elastic: bool = False
    topology: bool = False
    joint: bool = False


def route_pair(fabric, primary, secondary, decoder):
    return tuple(fabric.install(src, decoder, MODE, registered=True, plane="ub0")
                 for src in (primary, secondary))


def _seed_state(sim, store, device, *, name, kind, tokens, payload):
    key = StateKey("p4-synthetic", "KV+Linear-v1", "tenant", f"{kind}/{tokens}",
                   "synthetic-conversation", "0", 0, device)
    mem = sim.Alloc(device, payload, 64)
    store.reserve(key, name, allocation=mem, nbytes=payload, mutable=False)
    store.begin_write(key)
    store.complete_write(key)
    return key, mem


@dataclass
class ReplayResults:
    rows: list
    evidence: dict
    failed: dict
    placements: list
    fragmentation_samples: list
    memory_payload_bytes: dict
    allocation_attempts: int = 0
    allocation_failures: int = 0


def _install_group(sim, topo, fabric, flags, *, group, rank_names, previous, following,
                   baseline, factorial, results):
    """Install one group into the shared engine; no private world or clock."""
    from .alloc_elastic import AllocationArena, make_allocator
    from .place_topo import BlindPlacement, PlacementConfig, TopologyPlacement
    from .reuse_joint import IndependentReuse, JointReuse, LocationCost, ReuseProfile

    allocation_mode = "elastic" if flags.elastic else baseline
    prefix = f"g{group:02}"
    home = f"p4:{prefix}"
    primary, secondary, decoder, background_dst = rank_names
    streams = {device: topo.install_compute(sim, device)["stream"] for device in rank_names}
    numa = topo.endpoints[decoder].numa
    workers = topo.install_compute(sim, numa)
    cpu = workers["scheduler"]
    stream = streams[decoder]
    broker = ProposalBroker(sim, cpu, policy_cost_ns=COST_NS)
    default_paths = route_pair(fabric, primary, secondary, decoder)
    load_path = fabric.install(primary, following[-1], MODE, registered=True, plane="ub0")
    ring_buffers = tuple(sim.Alloc(device, BACKGROUND_BYTES, 64) for device in (primary, following[-1]))
    # These fixed synthetic work buffers remain live for all replay waves, in
    # the actual modeled HBM/DDR budgets, but are not reusable cache payload.
    for device in (secondary, decoder):
        sim.Alloc(device, CONTEXT_BYTES, 64)
    sim.Alloc(numa, HOST_TRACE_BYTES, 64)
    # Physical scope is only the already-installed candidates for this group,
    # not all UB/HBM resources in the 64-card simulator.
    route_resources = tuple(sorted({
        resource for token in default_paths for leg in fabric.route(token).legs
        for resource, _ in leg.demand
    }))
    # Intentionally isolate each research factor. Both placement variants see
    # the same replicas and use the same P1 async copy backend. One route is
    # busy with real competing traffic at the decision tick.
    byte_count = 64 * 1024
    pconf = PlacementConfig(state_kind="history_kv", operation="demand",
                            unit_bytes=byte_count, recompute_ns=3_000_000, prefetch=False)
    placement = TopologyPlacement(pconf) if flags.topology else BlindPlacement(pconf)
    reuse = (JointReuse(local_location="local", profile=ReuseProfile(kv_ns_per_token=650, state_ns_per_token=350),
                        locations=(LocationCost("remote", "ub0", "out", setup_ns=25_000),))
             if flags.joint else IndependentReuse())
    allocation_policy = make_allocator(allocation_mode, page_bytes=64)
    capacity = {"local": 16_384 if baseline == "scaleup" else 8_192, "remote": 8_192}
    if factorial:
        capacity.pop("remote")  # Equal allocatable domains for both levels of A.
    arena = AllocationArena(capacities=capacity, units={"kv": 64, "state": 96},
                            alignment=32, lcm_limit=768, epoch=4, borrow_limit_bytes=2_048)
    sim.add_memory(f"{home}:local", capacity["local"])
    if "remote" in capacity:
        sim.add_memory(f"{home}:remote", capacity["remote"])
    # Low-tier state scope never receives remote readiness or raw content.
    truth = TruthState()
    local_k, local_h = _seed_state(sim, truth, decoder, name="local", kind="kv", tokens=48, payload=3_072)
    local_s, _ = _seed_state(sim, truth, decoder, name="local", kind="checkpoint", tokens=32, payload=64)
    remote_k, remote_h = _seed_state(sim, truth, secondary, name="remote", kind="kv", tokens=80, payload=5_120)
    remote_s, remote_state_h = _seed_state(sim, truth, secondary, name="remote", kind="checkpoint",
                                           tokens=80, payload=64)
    sim.record.emit(0, "p4_warm_manifest", group=prefix, local_kv=48, local_checkpoint=32, remote_joint=80)
    results.memory_payload_bytes.update({primary: byte_count, secondary: byte_count + 5_184,
                                          decoder: 3_136, background_dst: 0})
    history_buffers = {
        device: _seed_state(sim, truth, device, name=device, kind="history", tokens=96,
                            payload=byte_count)
        for device in (primary, secondary)
    }
    arena_handles = {}
    def count_failure(code):
        results.failed[code] = results.failed.get(code, 0) + 1

    def arrival(rid, arrive, outputs):
        row = dict(request_id=rid, arrival_ns=arrive, input_tokens=TOKENS, token_ticks_ns=[],
                   status="pending", trace_source="synthetic", ttft_target_ns=2_000_000, tpot_target_ns=150_000)
        ev = dict(full_kv_hit_tokens=0, checkpoint_hit_tokens=0, recomputed_tokens=0)
        results.rows.append(row)
        results.evidence[rid] = ev
        results.allocation_attempts += 1
        sim.record.emit(sim.now_ns, "request_arrival", request=rid, input_tokens=TOKENS)
        large = int(rid[-1]) % 2 == 0
        demand = api.AllocationDemand("kv" if large else "state", 4_608 if large else 1_536, 32)
        f = arena.stats(allocation_mode, demand.kind, align=demand.align)
        results.fragmentation_samples.append(dict(request_id=rid, kind=demand.kind,
                                          free_bytes=f.free_bytes,
                                          within_subpool=f.intra_unavailable_bytes,
                                          between_bands=f.inter_unavailable_bytes,
                                          allocatable_bytes=f.allocatable_bytes,
                                          pinned_bytes=f.pinned_bytes, inflight_bytes=f.inflight_bytes))
        scratch = []
        l1 = allocation_mode == "elastic"
        alloc_tier = "L1_state" if l1 else "L0_bare"

        def allocated(receipt, plan):
            if receipt.code is not Code.ACCEPTED or type(plan) not in (Grant, ReclaimPlan):
                count_failure("allocation:" + receipt.code.value)
                results.allocation_failures += 1
                row.update(status="rejected", finish_ns=sim.now_ns)
                return
            try_reserve = dict(domain="local", align=demand.align, tick=sim.now_ns,
                               allow_reclaim=type(plan) is ReclaimPlan,
                               reclaim_kind=plan.state_kind if type(plan) is ReclaimPlan else None)
            result = arena.preview(allocation_mode, rid, demand.kind, demand.bytes, **try_reserve)
            # No reclaimable warm cache in this scenario; other code may use arena
            # proposals, but must preflight physical frees and lifecycle separately.
            if result.evicted:
                count_failure("allocation:eviction_requires_live_closure")
                results.allocation_failures += 1
                row.update(status="rejected", finish_ns=sim.now_ns)
                return
            if not result.ok:
                arena.reserve(allocation_mode, rid, demand.kind, demand.bytes, **try_reserve)
                count_failure("allocation:" + str(result.reason))
                results.allocation_failures += 1
                row.update(status="rejected", finish_ns=sim.now_ns)
                return
            try:
                arena_handles[rid] = sim.Alloc(f"{home}:{result.domain}", demand.bytes, demand.align)
            except MemoryError:
                results.allocation_failures += 1
                count_failure("allocation:physical_capacity")
                row.update(status="rejected", finish_ns=sim.now_ns)
                return
            committed = arena.reserve(allocation_mode, rid, demand.kind, demand.bytes, **try_reserve)
            assert committed == result, "allocator diverged after physical preflight"
            sim.record.emit(sim.now_ns, "p4_allocate", request=rid,
                            domain=result.domain, borrowed_bytes=result.borrowed_bytes,
                            borrowed_band_bytes=result.borrowed_band_bytes)
            choose_reuse()

        def choose_reuse():
            tier = "L3_full" if flags.joint else "L1_state"
            req = api.ArrivedRequest(rid, arrive, TOKENS)
            truth.assert_ready((local_k,), owner="local")
            compat = (local_k.model_version, local_k.layout_version, local_k.prefix_id)
            local = local_ready(tier, (LocalRecord(LocalReadyEntry("local-kv", 48),
                                                    "tenant", "local", True, compat, local_k.generation,
                                                    topo.endpoints[decoder].numa),),
                                sharing_domain="tenant", instance="local", input_tokens=TOKENS,
                                compat_key=compat, generation=local_k.generation,
                                locality_domain=topo.endpoints[decoder].numa)
            # Do not even examine the remote ready candidate for the L1
            # control. Joint bundles are derived and revalidated from TruthState.
            joint_keys = {}
            view_scopes = {}
            global_bundles = ()
            if flags.joint:
                for label, owner, kv, state, boundary in (
                    ("local-joint", "local", local_k, local_s, 32),
                    ("remote-joint", "remote", remote_k, remote_s, 80),
                ):
                    if any((key.model_version, key.layout_version, key.prefix_id) != compat
                           or key.generation != local_k.generation for key in (kv, state)):
                        continue
                    try:
                        truth.assert_ready((kv, state), owner=owner)
                    except (KeyError, ValueError, RuntimeError, AssertionError):
                        continue
                    joint_keys[label] = ((kv, state), owner, boundary)
                global_bundles = global_ready(tier, "reuse", tuple(
                    api.ReadyBundle(label, boundary)
                    for label, (_, _, boundary) in joint_keys.items()), input_tokens=TOKENS)
                view_scopes["ready_prefixes"] = tuple(
                    PrefixStatus(label, owner, True) for label, (_, owner, _) in joint_keys.items())
            authorized = global_bundles if flags.joint else local
            candidates = {b.bundle_id: b.prefix_tokens for b in authorized}

            def settled(receipt, plan):
                bundle = plan.bundle_id if receipt.code is Code.ACCEPTED else None
                if receipt.code is not Code.ACCEPTED:
                    count_failure("reuse:" + receipt.code.value)
                ev["full_kv_hit_tokens"] = candidates.get(bundle, 0)
                ev["checkpoint_hit_tokens"] = candidates.get(bundle, 0) if flags.joint else 0
                # Number of unique input positions requiring replay by either
                # subpath. The compute events below charge Full and Linear separately.
                sim.record.emit(sim.now_ns, "p4_reuse", request=rid, bundle=bundle,
                                kv_hit=ev["full_kv_hit_tokens"], state_hit=ev["checkpoint_hit_tokens"])
                choose_placement(bundle, ev)

            def revalidate(plan):
                if plan.bundle_id is None:
                    return True
                try:
                    if flags.joint:
                        keys, owner, _ = joint_keys[plan.bundle_id]
                        truth.assert_ready(keys, owner=owner)
                    else:
                        truth.assert_ready((local_k,), owner="local")
                except (KeyError, ValueError, RuntimeError, AssertionError):
                    return False
                return True

            broker.invoke(action="reuse", scope=Scope(bundles=frozenset(candidates)),
                          generation=lambda: local_k.generation,
                          decide=lambda: reuse.select_prefix(
                              req, authorized, fabric.project(tier, (default_paths[1],)),
                              policy_view(sim, tier, role="reuse", scopes=view_scopes,
                                          allowed_global_bundles=global_bundles)),
                          apply=settled, request=rid, revalidate=revalidate)

        def choose_placement(bundle, ev):
            state = api.StateCandidate(f"{rid}:history")
            deadline = api.StateDeadline(state.state_id, arrive + row["ttft_target_ns"])
            tier = "L2_traffic" if flags.topology else "L1_state"
            provenance = "topology_policy" if flags.topology else "fixed_backend_default"

            def select():
                observed = policy_view(sim, tier, role="placement", scopes=(
                    dict(traffic_resources=route_resources, inflight_resources=route_resources)
                    if flags.topology else {}
                ))
                if flags.topology:
                    return placement.place((state,), (deadline,), fabric.project(tier, default_paths),
                                           observed)
                # A blind policy cannot select a route it was not shown.
                # Stable baseline routing is not counted as policy attribution.
                eligible = placement.default_candidates((state,), observed)
                return TransferPlan((TransferEntry(state.state_id, default_paths[0]),)) if eligible else TransferPlan()

            def selected(receipt, proposal):
                chosen = proposal.entries if receipt.code is Code.ACCEPTED else ()
                if receipt.code is not Code.ACCEPTED:
                    count_failure("placement:" + receipt.code.value)
                intents = []
                if chosen:
                    token = chosen[0].route_token
                    route = fabric.route(token)
                    results.placements.append(default_paths.index(token))
                    sim.record.emit(sim.now_ns, "p4_placement", request=rid,
                                    candidate=default_paths.index(token), attribution=provenance)
                    key, buffer = history_buffers[route.src]
                    truth.assert_ready((key,), owner=route.src)
                    intents.append(CopyIntent(api.CopyPlan(route.src, route.dst, byte_count,
                                                          0, (), token, MODE), (buffer,)))
                if bundle == "remote-joint":
                    token = default_paths[1]
                    route = fabric.route(token)
                    # Explicitly move both Full and recurrent bytes before
                    # crediting the joint restore as usable.
                    for n, buffer in ((5_120, remote_h), (64, remote_state_h)):
                        intents.append(CopyIntent(api.CopyPlan(route.src, route.dst, n,
                                                              0, (), token, MODE), (buffer,)))
                # P1 physically pins backed intents for the duration of each
                # submitted copy. The runtime never treats issuance as readiness.
                def ready(ok, handles):
                    if not ok:
                        count_failure("transfer:physical_failure")
                        row["history_fallback"] = True
                        ev.update(full_kv_hit_tokens=0, checkpoint_hit_tokens=0)
                    elif not chosen:
                        # Copy skipped: run the available local history compute proxy.
                        row["history_fallback"] = True
                    compute(outputs, handles if ok else ())
                if intents:
                    try:
                        out = sim.Alloc(decoder, sum(item.plan.bytes for item in intents), 64)
                    except MemoryError:
                        ready(False, ())
                        return
                    scratch.append(out)
                    intents = [CopyIntent(item.plan, (*item.buffers, out)) for item in intents]
                batch_handles = transfer_batch(sim, intents, finish=ready)
                for index, handle in enumerate(batch_handles):
                    sim.record.emit(sim.now_ns, "p4_request_copy", request=rid, copy=handle,
                                    state=state.state_id if chosen and index == 0 else bundle)

            authorized = default_paths if flags.topology else default_paths[:1]
            scope = Scope(states=frozenset((state.state_id,)), routes=frozenset(authorized),
                          state_route_pairs=frozenset((state.state_id, token) for token in authorized))
            broker.invoke(action="place", scope=scope, generation=lambda: 0,
                          decide=select, apply=selected, request=rid)

        def compute(outputs, ready_copies):
            kv = TOKENS - ev["full_kv_hit_tokens"]
            linear = TOKENS - ev["checkpoint_hit_tokens"]
            work_ns = 3_000 + 650 * kv + 350 * linear + (120_000 if row.get("history_fallback") else 0)
            read = 64 * max(1, kv + linear)
            def next_token(_):
                row["token_ticks_ns"].append(sim.now_ns)
                sim.record.emit(sim.now_ns, "token", request=rid, index=len(row["token_ticks_ns"]) - 1)
                if len(row["token_ticks_ns"]) < outputs:
                    sim.device_op("p4_decode", claims=((stream, 1),), compute_ns=20_000,
                                  request=rid, on_complete=next_token)
                else:
                    row.update(status="completed", finish_ns=sim.now_ns)
                    arena.release(rid)
                    sim.Free(arena_handles.pop(rid))
                    for buffer in scratch:
                        sim.Free(buffer)
            def prefill_done(_):
                # The first 80 positions were seen in the synthetic history.
                # The last 16 are new tokens, not "recompute".
                ev["recomputed_tokens"] = max(0, 80 - min(ev["full_kv_hit_tokens"],
                                                          ev["checkpoint_hit_tokens"]))
                sim.record.emit(sim.now_ns, "p4_first_decode_gate", request=rid, copies=ready_copies)
                sim.device_op("p4_decode", claims=((stream, 1),), compute_ns=20_000,
                              request=rid, ready_copies=ready_copies, on_complete=next_token)

            sim.device_op("p4_prefill_replay", claims=((stream, 1),), compute_ns=work_ns,
                          memory_bytes=read, demand=((f"hbm:{decoder}:read", 1),
                                                    (f"hbm:{decoder}:shared", 1)),
                          request=rid, ready_copies=ready_copies, on_complete=prefill_done)
        broker.invoke(action="allocate", scope=Scope(state_kinds=frozenset(("kv", "state"))),
                      generation=lambda: 0,
                      decide=lambda: allocation_policy.allocate(
                          demand, policy_view(sim, alloc_tier, role="allocation",
                              scopes=dict(window_ns=100_000, generation=0,
                                          pools=(f"{home}:local",), page_bytes=64))),
                      apply=allocated, request=rid)

    def ring_load():
        # Fixed exogenous physical traffic; the neighbor's chosen treatment
        # cannot change its competitor. A real P1 route debits both endpoints.
        h = sim.CopyAsync(api.CopyPlan(primary, following[-1], BACKGROUND_BYTES, 0, (), load_path, MODE))
        sim.protect_copy_buffers(h, ring_buffers)

    def context_scans():
        # Secondary participates even with a blind policy, and decoder work
        # overlaps the ring loads even when all foreground allocations reject.
        for device, label in ((secondary, "p4_secondary_scan"), (decoder, "p4_decoder_context_scan")):
            sim.device_op(label, claims=((streams[device], 1),), compute_ns=100_000,
                          memory_bytes=CONTEXT_BYTES,
                          demand=((f"hbm:{device}:read", 1), (f"hbm:{device}:shared", 1)))

    def host_prepare():
        sim.cpu_task(workers["general"], 20_000, kind="p4_host_prepare")
        sim.device_op("p4_host_ddr", claims=((workers["general"], 1),), compute_ns=10_000,
                      memory_bytes=HOST_TRACE_BYTES,
                      demand=((f"ddr:{numa}:read", 1), (f"ddr:{numa}:shared", 1)))

    # Waves are simultaneous even when individual paths/CPU slots contend.
    # A diagnostic event records placement of the fixed workload, not evidence
    # that it actually ran (the resource accounting below proves that).
    sim.record.emit(0, "p4_group_manifest", group=prefix, ranks=rank_names,
                    next_background_dst=following[-1], previous_background_src=previous[0], numa=numa)
    for rid, tick, count in TRACE:
        rr = f"{prefix}:{rid}"
        sim.schedule(tick, api.Phase.ADMISSION, lambda rid=rr, tick=tick, count=count:
                     arrival(rid, tick, count))
        sim.schedule(tick - 100_000, api.Phase.ADMISSION, ring_load)
        sim.schedule(tick - 50_000, api.Phase.ADMISSION, context_scans)
        sim.schedule(tick - 50_000, api.Phase.ADMISSION, host_prepare)


def run_cell(flags=Flags(), *, baseline="static", seed=43, factorial=False, output=None,
             active_devices=FULL_RANKS, timing=None):
    """Replay one treatment in one engine (64 active ranks, or four for quick debugging).

    Local timing diagnostics, if requested, never enter the config, canonical
    events, metrics, or report used for deterministic double-run verification.
    """
    from ..metrics.rows import build_rows

    if baseline not in BASELINES:
        raise ValueError("unknown baseline")
    if type(active_devices) is not int or active_devices not in (GROUP_SIZE, FULL_RANKS):
        raise ValueError("active devices must be 4 (debug) or 64 (T3)")
    start = perf_counter_ns()
    profile_bytes = files("superpod_sim.params").joinpath("atlas950-64.yaml").read_bytes()
    config = {"scenario": "p4_atlas950_64_controlled_v2", "profile": "atlas950-64",
              "profile_sha256": sha256(profile_bytes).hexdigest(),
              "trace": TRACE, "flags": asdict(flags), "baseline": baseline,
              "active_devices": active_devices, "prefetch": False, "factorial": factorial,
              "seed": seed, "calibrated": False, "group_size": GROUP_SIZE,
              "policy_cpu_ns": COST_NS, "common_backend": MODE.value}
    sim = SimKernel(seed=seed, config=config)
    topo = build_topology("atlas950-64")
    fabric = FabricIssuer(sim, topo)
    groups = tuple(tuple(f"npu{i+j}" for j in range(GROUP_SIZE))
                   for i in range(0, active_devices, GROUP_SIZE))
    rr = ReplayResults([], {}, {}, [], [], {})
    for group, ranks in enumerate(groups):
        _install_group(sim, topo, fabric, flags, group=group, rank_names=ranks,
                       previous=groups[group-1], following=groups[(group+1) % len(groups)],
                       baseline=baseline, factorial=factorial, results=rr)
    installed = perf_counter_ns()
    sim.run()
    ran = perf_counter_ns()
    assert_byte_conservation(sim)
    sim.resources.validate()
    active_ranks = sorted((rank for ranks in groups for rank in ranks
                           if sim.record.resource_bytes.get(f"hbm:{rank}:shared", 0)),
                          key=lambda rank: int(rank.removeprefix("npu")))
    active_numa = sorted({topo.endpoints[ranks[2]].numa for ranks in groups
                          if sim.record.resource_bytes.get(f"ddr:{topo.endpoints[ranks[2]].numa}:shared", 0)},
                         key=lambda domain: int(domain.removeprefix("numa")))
    if len(active_ranks) != active_devices or len(active_numa) != len(groups):
        raise AssertionError("physical resource debits do not prove all scheduled groups activated")
    starts = defaultdict(deque)
    hbm_endpoints = {f"hbm:{rank}:shared" for rank in active_ranks}
    hbm_deltas = defaultdict(lambda: defaultdict(int))
    for event in sim.record.events:
        if event["event"] == "wire" and event["resource"] in hbm_endpoints:
            hbm_deltas[event["start_ns"]][event["resource"]] += 1
            hbm_deltas[event["tick_ns"]][event["resource"]] -= 1
        req = event.get("request")
        if req not in rr.evidence or event["event"] not in {"op_start", "op_complete"}:
            continue
        key = (req, event["op"])
        if event["event"] == "op_start":
            starts[key].append(event["tick_ns"])
        else:
            duration = event["tick_ns"] - starts[key].popleft()
            rr.evidence[req]["instance_ns"] = rr.evidence[req].get("instance_ns", 0) + duration
    assert all(not q for q in starts.values())
    current = defaultdict(int)
    hbm_peak = 0
    for tick in sorted(hbm_deltas):
        for resource, delta in hbm_deltas[tick].items():
            current[resource] += delta
        hbm_peak = max(hbm_peak, sum(count > 0 for count in current.values()))
    if hbm_peak != active_devices:
        raise AssertionError(f"only {hbm_peak} accelerators shared a concurrent physical service interval")
    fragmentation = {key: (sum(f[key] for f in rr.fragmentation_samples),
                           sum(f["free_bytes"] for f in rr.fragmentation_samples))
                     for key in ("within_subpool", "between_bands")}
    result = build_rows(rr.rows, start_ns=0, end_ns=sim.now_ns, request_evidence=rr.evidence,
                        sim=sim, allocation=(rr.allocation_failures, rr.allocation_attempts),
                        candidate_failures=rr.failed, fragmentation=fragmentation,
                        memory_payload_bytes=rr.memory_payload_bytes)
    result.update(config=config, placements=rr.placements, canonical_sha256=sim.record.events_hash(),
                  fragmentation_samples=rr.fragmentation_samples,
                  activation=dict(active_npu_ranks=active_ranks, active_numa_domains=active_numa,
                                  request_groups=len(groups), concurrent_hbm_ranks=hbm_peak))
    metric_end = perf_counter_ns()
    if output is not None:
        sim.record.write(output)
        (Path(output) / "p4_metrics.json").write_text(
            json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if timing is not None:
        end = perf_counter_ns()
        timing.update(graph_and_workload_setup_ns=installed-start, simulation_ns=ran-installed,
                      verification_and_metrics_ns=metric_end-ran, serialization_ns=end-metric_end,
                      total_ns=end-start)
    return result


def run_matrix(output, *, active_devices=FULL_RANKS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter_ns()
    baselines = {}
    timing = {"note": "local diagnostic only; timing is excluded from canonical replay",
              "active_devices": active_devices, "runs": {}}

    def cell(run, **kwargs):
        sample = {}
        result = run_cell(active_devices=active_devices, timing=sample, **kwargs)
        timing["runs"][run] = sample
        return result

    for routine in BASELINES:
        name = "baseline-" + routine
        a = cell(name, baseline=routine, output=output / name)
        b = cell(name + "-verify", baseline=routine)
        if a != b:
            raise AssertionError(f"baseline {routine} did not reproduce")
        baselines[routine] = a
    rows = []
    for combo in product((False, True), repeat=3):
        name = "cell-" + "".join(str(int(x)) for x in combo)
        rows.append(cell(name, flags=Flags(*combo), factorial=True, output=output / name))
    manifest = dict(baselines=baselines, factorial=rows, synthetic=True,
                    scope="controlled-event-replay-not-serving-runtime")
    (output / "matrix.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                                        encoding="utf-8")
    timing["total_ns"] = perf_counter_ns() - start
    (output / "timing_diagnostic.json").write_text(
        json.dumps(timing, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--active-devices", type=int, choices=(GROUP_SIZE, FULL_RANKS),
                        default=FULL_RANKS, help="4 for debug only; T3 requires 64")
    args = parser.parse_args()
    report = run_matrix(args.output, active_devices=args.active_devices)
    print(json.dumps({"baselines": len(report["baselines"]), "cells": len(report["factorial"]),
                      "active_devices": args.active_devices, "data": "synthetic", "calibrated": False}))


if __name__ == "__main__":
    main()
