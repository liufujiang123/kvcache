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

from ..frozen import engine_api as api
from ..frozen.views import PrefixStatus
from ..runtime.authorization import PolicyArgumentIssuer
from ..simkernel.invariants import assert_byte_conservation
from ..simkernel.kernel import SimKernel
from ..topology.generator import build_topology
from ..truthstate.store import StateKey, TruthState
from .contracts import Grant, LocalReadyEntry, ReclaimPlan, TransferEntry, TransferPlan
from .gateway import (Code, CopyIntent, FabricIssuer, LocalRecord, ProposalBroker, Scope,
                      global_ready, local_ready, transfer_batch)


BASELINES = ("static", "dynamic", "lru", "scaleup")
MODE = api.CopyMode.REGISTERED_ASYNC
TOKENS = 96
COST_NS = 1_000
TRACE = tuple((f"r{i}", 150_000 + i * 3_000_000, 3) for i in range(4))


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


def run_cell(flags=Flags(), *, baseline="static", seed=43, factorial=False, output=None):
    """No measured hardware timings; directional flows and CPU run on P1."""
    from .alloc_elastic import AllocationArena, make_allocator
    from .place_topo import BlindPlacement, PlacementConfig, TopologyPlacement
    from .reuse_joint import IndependentReuse, JointReuse, LocationCost, ReuseProfile
    from ..metrics.rows import build_rows

    if baseline not in BASELINES:
        raise ValueError("unknown baseline")
    allocation_mode = "elastic" if flags.elastic else baseline
    profile_bytes = files("superpod_sim.params").joinpath("atlas950-64.yaml").read_bytes()
    config = {"scenario": "p4_atlas950_64_controlled_v1", "profile": "atlas950-64",
              "profile_sha256": sha256(profile_bytes).hexdigest(),
              "trace": TRACE, "flags": asdict(flags), "baseline": baseline,
              "active_devices": 4, "prefetch": False, "factorial": factorial, "seed": seed, "calibrated": False,
              "policy_cpu_ns": COST_NS, "common_backend": MODE.value}
    sim = SimKernel(seed=seed, config=config)
    topo = build_topology("atlas950-64")
    fabric = FabricIssuer(sim, topo)
    primary, secondary, decoder, background_dst = "npu0", "npu1", "npu2", "npu3"
    for device in (primary, secondary, decoder, background_dst):
        topo.install_compute(sim, device)
    cpu = topo.install_compute(sim, topo.endpoints[decoder].numa)["scheduler"]
    stream = topo.install_compute(sim, decoder)["stream"]
    broker = ProposalBroker(sim, cpu, policy_cost_ns=COST_NS)
    default_paths = route_pair(fabric, primary, secondary, decoder)
    load_path = fabric.install(primary, background_dst, MODE, registered=True, plane="ub0")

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
    sim.add_memory("p4:local", capacity["local"])
    if "remote" in capacity:
        sim.add_memory("p4:remote", capacity["remote"])
    # Low-tier state scope never receives remote readiness or raw content.
    truth = TruthState()
    local_k, local_h = _seed_state(sim, truth, decoder, name="local", kind="kv", tokens=48, payload=3_072)
    local_s, _ = _seed_state(sim, truth, decoder, name="local", kind="checkpoint", tokens=32, payload=64)
    remote_k, remote_h = _seed_state(sim, truth, secondary, name="remote", kind="kv", tokens=80, payload=5_120)
    remote_s, remote_state_h = _seed_state(sim, truth, secondary, name="remote", kind="checkpoint",
                                           tokens=80, payload=64)
    sim.record.emit(0, "p4_warm_manifest", local_kv=48, local_checkpoint=32, remote_joint=80)
    rows, evidence, failed = [], {}, {}
    placements = []
    history_buffers = {
        device: _seed_state(sim, truth, device, name=device, kind="history", tokens=96,
                            payload=byte_count)
        for device in (primary, secondary)
    }
    arena_handles = {}
    allocation_attempts = 0
    allocation_failures = 0
    fragmentation_samples = []

    def count_failure(code):
        failed[code] = failed.get(code, 0) + 1

    def arrival(rid, arrive, outputs):
        nonlocal allocation_attempts
        row = dict(request_id=rid, arrival_ns=arrive, input_tokens=TOKENS, token_ticks_ns=[],
                   status="pending", trace_source="synthetic", ttft_target_ns=2_000_000, tpot_target_ns=150_000)
        ev = dict(full_kv_hit_tokens=0, checkpoint_hit_tokens=0, recomputed_tokens=0)
        rows.append(row)
        evidence[rid] = ev
        allocation_attempts += 1
        sim.record.emit(sim.now_ns, "request_arrival", request=rid, input_tokens=TOKENS)
        large = int(rid[-1]) % 2 == 0
        demand = api.AllocationDemand("kv" if large else "state", 4_608 if large else 1_536, 32)
        f = arena.stats(allocation_mode, demand.kind, align=demand.align)
        fragmentation_samples.append(dict(request_id=rid, kind=demand.kind,
                                          free_bytes=f.free_bytes,
                                          within_subpool=f.intra_unavailable_bytes,
                                          between_bands=f.inter_unavailable_bytes,
                                          allocatable_bytes=f.allocatable_bytes,
                                          pinned_bytes=f.pinned_bytes, inflight_bytes=f.inflight_bytes))
        scratch = []
        l1 = allocation_mode == "elastic"
        alloc_tier = "L1_state" if l1 else "L0_bare"

        def allocated(receipt, plan):
            nonlocal allocation_failures
            if receipt.code is not Code.ACCEPTED or type(plan) not in (Grant, ReclaimPlan):
                count_failure("allocation:" + receipt.code.value)
                allocation_failures += 1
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
                allocation_failures += 1
                row.update(status="rejected", finish_ns=sim.now_ns)
                return
            if not result.ok:
                arena.reserve(allocation_mode, rid, demand.kind, demand.bytes, **try_reserve)
                count_failure("allocation:" + str(result.reason))
                allocation_failures += 1
                row.update(status="rejected", finish_ns=sim.now_ns)
                return
            try:
                arena_handles[rid] = sim.Alloc(f"p4:{result.domain}", demand.bytes, demand.align)
            except MemoryError:
                allocation_failures += 1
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
            truth.assert_ready((local_k, local_s), owner="local")
            truth.assert_ready((remote_k, remote_s), owner="remote")
            compat = (local_k.model_version, local_k.layout_version, local_k.prefix_id)
            local = local_ready(tier, (LocalRecord(LocalReadyEntry("local-kv", 48),
                                                    "tenant", "local", True, compat, local_k.generation,
                                                    topo.endpoints[decoder].numa),),
                                sharing_domain="tenant", instance="local", input_tokens=TOKENS,
                                compat_key=compat, generation=local_k.generation,
                                locality_domain=topo.endpoints[decoder].numa)
            global_bundles = global_ready(tier, "reuse",
                                          (api.ReadyBundle("local-joint", 32),
                                           api.ReadyBundle("remote-joint", 80)),
                                          input_tokens=TOKENS)
            authorized = global_bundles if flags.joint else local
            view_scopes = dict(ready_prefixes=(PrefixStatus("local-joint", "local", True),
                                              PrefixStatus("remote-joint", "remote", True)))
            issuer = PolicyArgumentIssuer(sim, tier)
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

            broker.invoke(action="reuse", scope=Scope(bundles=frozenset(candidates)),
                          generation=lambda: 0,
                          decide=lambda: reuse.select_prefix(req, authorized, fabric.project(tier, (default_paths[1],)),
                                                             issuer._view(view_scopes)),
                          apply=settled, request=rid)

        def choose_placement(bundle, ev):
            state = api.StateCandidate("history")
            deadline = api.StateDeadline(state.state_id, arrive + row["ttft_target_ns"])
            tier = "L2_traffic" if flags.topology else "L1_state"
            issuer = PolicyArgumentIssuer(sim, tier)
            provenance = "topology_policy" if flags.topology else "fixed_backend_default"

            def select():
                observed = issuer._view(dict(
                    traffic_resources=tuple(sorted(sim.resources.bandwidth)),
                    inflight_resources=tuple(sorted(sim.resources.bandwidth))))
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
                    placements.append(default_paths.index(token))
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
                def ready(ok, _):
                    if not ok:
                        count_failure("transfer:physical_failure")
                        row["history_fallback"] = True
                        ev.update(full_kv_hit_tokens=0, checkpoint_hit_tokens=0)
                    elif not chosen:
                        # Copy skipped: run the available local history compute proxy.
                        row["history_fallback"] = True
                    compute(outputs)
                if intents:
                    try:
                        out = sim.Alloc(decoder, sum(item.plan.bytes for item in intents), 64)
                    except MemoryError:
                        ready(False, ())
                        return
                    scratch.append(out)
                    intents = [CopyIntent(item.plan, (*item.buffers, out)) for item in intents]
                transfer_batch(sim, intents, finish=ready)

            authorized = default_paths if flags.topology else default_paths[:1]
            scope = Scope(states=frozenset((state.state_id,)), routes=frozenset(authorized))
            broker.invoke(action="place", scope=scope, generation=lambda: 0,
                          decide=select, apply=selected, request=rid)

        def compute(outputs):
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
                sim.device_op("p4_decode", claims=((stream, 1),), compute_ns=20_000,
                              request=rid, on_complete=next_token)

            sim.device_op("p4_prefill_replay", claims=((stream, 1),), compute_ns=work_ns,
                          memory_bytes=read, demand=((f"hbm:{decoder}:read", 1),
                                                    (f"hbm:{decoder}:shared", 1)),
                          request=rid, on_complete=prefill_done)
        broker.invoke(action="allocate", scope=Scope(state_kinds=frozenset(("kv", "state"))),
                      generation=lambda: 0,
                      decide=lambda: allocation_policy.allocate(
                          demand, sim.view(alloc_tier, window_ns=100_000, generation=0,
                                           pools=("p4:local",), page_bytes=64)),
                      apply=allocated, request=rid)

    for rid, tick, count in TRACE:
        sim.schedule(tick, api.Phase.ADMISSION, lambda rid=rid, tick=tick, count=count:
                     arrival(rid, tick, count))
        sim.schedule(tick - 100_000, api.Phase.ADMISSION, lambda: sim.CopyAsync(api.CopyPlan(
            primary, background_dst, 128 * 1024**2, 0, (), load_path, MODE)))
    sim.run()
    assert_byte_conservation(sim)
    sim.resources.validate()
    starts = defaultdict(deque)
    for event in sim.record.events:
        req = event.get("request")
        if req not in evidence or event["event"] not in {"op_start", "op_complete"}:
            continue
        key = (req, event["op"])
        if event["event"] == "op_start":
            starts[key].append(event["tick_ns"])
        else:
            duration = event["tick_ns"] - starts[key].popleft()
            evidence[req]["instance_ns"] = evidence[req].get("instance_ns", 0) + duration
    assert all(not q for q in starts.values())
    fragmentation = {key: (sum(f[key] for f in fragmentation_samples),
                           sum(f["free_bytes"] for f in fragmentation_samples))
                     for key in ("within_subpool", "between_bands")}
    result = build_rows(rows, start_ns=0, end_ns=sim.now_ns, request_evidence=evidence,
                        sim=sim, allocation=(allocation_failures, allocation_attempts),
                        candidate_failures=failed, fragmentation=fragmentation,
                        memory_payload_bytes={primary: byte_count, secondary: byte_count + 5_184,
                                              decoder: 3_136, background_dst: 0})
    result.update(config=config, placements=placements, canonical_sha256=sim.record.events_hash(),
                  fragmentation_samples=fragmentation_samples)
    if output is not None:
        sim.record.write(output)
        (Path(output) / "p4_metrics.json").write_text(
            json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


def run_matrix(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    baselines = {}
    for routine in BASELINES:
        a = run_cell(baseline=routine, output=output / ("baseline-" + routine))
        b = run_cell(baseline=routine)
        if a != b:
            raise AssertionError(f"baseline {routine} did not reproduce")
        baselines[routine] = a
    rows = []
    for combo in product((False, True), repeat=3):
        name = "cell-" + "".join(str(int(x)) for x in combo)
        rows.append(run_cell(Flags(*combo), factorial=True, output=output / name))
    manifest = dict(baselines=baselines, factorial=rows, synthetic=True,
                    scope="controlled-event-replay-not-serving-runtime")
    (output / "matrix.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                                        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_matrix(args.output)
    print(json.dumps({"baselines": len(report["baselines"]), "cells": len(report["factorial"]),
                      "data": "synthetic", "calibrated": False}))


if __name__ == "__main__":
    main()
