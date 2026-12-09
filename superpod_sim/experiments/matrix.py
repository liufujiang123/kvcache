"""P5 64-rank P1/P4 controlled paired replay; entirely synthetic Full+Linear proxies.

Run `python -m superpod_sim.experiments.matrix --output out --phase both`.
The wall clock (including graph build, replay, verification and serialization)
is diagnostic only; it is never placed in canonical events or metrics.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.resources import files
from itertools import product
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from ..frozen import engine_api as api
from ..frozen.views import PrefixStatus
from ..metrics.rows import build_rows
from ..policies.alloc_elastic import AllocationArena, make_allocator
from ..policies.contracts import Grant, LocalReadyEntry, ReclaimPlan, TransferEntry, TransferPlan
from ..policies.gateway import (Code, CopyIntent, FabricIssuer, LocalRecord, ProposalBroker, Scope,
                               global_ready, local_ready, policy_view, transfer_batch)
from ..policies.place_topo import BlindPlacement, PlacementConfig, TopologyPlacement
from ..policies.replay import Flags, route_pair
from ..policies.reuse_joint import IndependentReuse, JointReuse, LocationCost, ReuseProfile, replay_work
from ..simkernel.invariants import assert_byte_conservation
from ..simkernel.kernel import SimKernel
from ..topology.generator import build_topology
from ..truthstate.store import StateKey, TruthState

SCHEMA = 1
BASIS = "synthetic_full_linear_proxy_not_device_calibrated"
RANKS = 64
GROUPS = 16
MODE = api.CopyMode.REGISTERED_ASYNC
NS = 10**9
SEEDS = (43, 71, 89, 107, 131, 149, 173, 197)
CORE = 3
# Operational review ceiling for this CLI, not an original grant budget.
DEFAULT_REVIEW_SECONDS = 300
PLAN_SAFETY = 2
UNSUPPORTED = {
    "actual_open_weight_models": "no weights/kernel trace or target device calibration; proxy families only",
    "cross_cabinet": "atlas950-64 uses one equivalent cabinet; no cross-cabinet measurement or synthetic claim",
    "heterogeneous_pd": "matrix uses colocated inference; T3/P3 P/D correctness smoke is separate",
    "ep_fanin": "competing UB transfer uses a fixed ring, not measured collective/EP traffic",
    "deployed_1024": "only structural topology validation outside this matrix",
    "sparse_and_csa2_swa": "Full+Linear only",
    "production_agent_trace": "synthetic repeated conversations; no business/agent trace supplied",
}

@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    prompt: tuple[int, int]
    gap_ns: int
    warm: bool
    skew: float
    ring_bytes: int

@dataclass(frozen=True, slots=True)
class Family:
    name: str
    kv_ns: int
    state_ns: int
    kv_bytes: int
    state_bytes: int

SCENARIOS = (
    Scenario("warm-low-balanced", (96, 160), 2_900_000, True, .50, 64 * 1024**2),
    Scenario("warm-burst-skewed", (96, 192), 2_100_000, True, .90, 192 * 1024**2),
    Scenario("cold-long-context", (480, 768), 3_000_000, False, .90, 64 * 1024**2),
    Scenario("warm-long-skewed", (480, 896), 2_500_000, True, .95, 128 * 1024**2),
    Scenario("cold-burst-balanced", (128, 256), 2_100_000, False, .50, 160 * 1024**2),
)
FAMILIES = (Family("full-heavy-proxy", 580, 260, 64, 96),
            Family("linear-heavy-proxy", 340, 720, 48, 256))

@dataclass(frozen=True, slots=True)
class Treatment:
    label: str
    flags: Flags
    allocation: str
    comparison: str
    reuse_mode: str = "cost"

FACTORIAL = tuple(Treatment(
    "cell-" + "".join(str(int(x)) for x in combo), Flags(*combo),
    "elastic" if combo[0] else "static", "factorial",
) for combo in product((False, True), repeat=3))
BASELINES = tuple(Treatment("baseline-"+mode, Flags(), mode, tag) for mode, tag in (
    ("static", "same_local_capacity"), ("dynamic", "same_local_capacity"),
    ("lru", "equal_total_capacity_different_access"), ("scaleup", "unpaired_extra_capacity"),
)) + (Treatment("baseline-strong", Flags(joint=True), "dynamic",
                "same_local_capacity_dynamic_joint_longest_proxy", "longest"),)
TREATMENTS = FACTORIAL + BASELINES

@dataclass(frozen=True, slots=True)
class Request:
    rid: str
    group: int
    tick: int
    tokens: int
    outputs: int
    session: int
    replayable: int
    bytes: int
    kind: str


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _write(path, value):
    path.write_text(_dump(value), encoding="utf-8")


def _digest(value):
    return sha256(_dump(value).encode()).hexdigest()


def workload(scenario: Scenario, family: Family, seed: int):
    """Fixed input per treatment. SEED changes arrivals, lengths, sessions and ask size."""
    rng = random.Random(seed)
    requests = []
    for wave in range(4):
        for group in range(GROUPS):
            tokens = rng.randrange(*scenario.prompt)
            tick = 200_000 + wave * scenario.gap_ns + rng.randrange(0, 20_001)
            session = int(rng.random() > scenario.skew)
            replayable = min(tokens-1, (tokens * (3 if session == 0 else 2)) // 4)
            # Atomic demands are typed. Large KV demands put pressure on the
            # static half-pool even at idle; the same set is used across arms.
            kind = ("kv", "state")[(wave+group)%2]
            demand = (4352 + 64*(tokens % 14)) if kind == "kv" else (
                768 + 16*((tokens + family.state_bytes) % 32))
            requests.append(Request(f"g{group:02}:r{wave}", group, tick, tokens,
                                    rng.randrange(2, 6), session, replayable, demand, kind))
    return tuple(sorted(requests, key=lambda r: (r.tick, r.rid)))


def _background(sim, topo, fabric, scenario, roles, target):
    primary, secondary, decoder, _ = roles
    numa = topo.endpoints[decoder].numa
    cpu = topo.install_compute(sim, numa)["scheduler"]
    route = fabric.install(primary, target, MODE, registered=True, plane="ub0")
    buffers = tuple(sim.Alloc(x, scenario.ring_bytes, 64) for x in (primary, target))
    ctx, host = 4 * 1024**2, 1 * 1024**2
    for ep in (secondary, decoder):
        sim.Alloc(ep, ctx, 64)
    sim.Alloc(numa, host, 64)

    def wave():
        h = sim.CopyAsync(api.CopyPlan(primary, target, scenario.ring_bytes, 0, (), route, MODE))
        sim.protect_copy_buffers(h, buffers)

    def scans():
        sim.cpu_task(cpu, 14_000, kind="p5_host_batch")
        for ep in (secondary, decoder):
            sim.device_op("p5_context_scan", claims=((f"{ep}:stream", 1),), memory_bytes=ctx,
                          demand=((f"hbm:{ep}:read", 1), (f"hbm:{ep}:shared", 1)))
        sim.device_op("p5_host_ddr", memory_bytes=host,
                      demand=((f"ddr:{numa}:read", 1), (f"ddr:{numa}:shared", 1)))

    for w in range(4):
        epoch = 200_000 + w * scenario.gap_ns
        sim.schedule(epoch-120_000, api.Phase.ADMISSION, wave)
        sim.schedule(epoch-60_000, api.Phase.ADMISSION, scans)
    return cpu


@dataclass(frozen=True, slots=True)
class Bundle:
    kv: StateKey
    state: StateKey
    kv_mem: str
    state_mem: str
    full: int
    checkpoint: int
    location: str


def _reserve_bundle(sim, truth, family, role, endpoint, sid, full, checkpoint, generation=0):
    # Physical objects allocated, written, and then published in one fixture
    # completion event, not pre-read from the unseen request stream.
    created = []
    for name, boundary, n in (("kv", full, full*family.kv_bytes),
                             ("state", checkpoint, family.state_bytes)):
        k = StateKey(family.name+"-v1", "full-linear-proxy-bf16", "tenant", f"{name}/{boundary}",
                     f"session-{sid}", "0", generation, endpoint)
        mem = sim.Alloc(endpoint, n, 64)
        truth.reserve(k, role, allocation=mem, nbytes=n, mutable=False)
        truth.begin_write(k)
        truth.complete_write(k)
        created.append((k, mem))
    return Bundle(created[0][0], created[1][0], created[0][1], created[1][1], full, checkpoint, role)


@dataclass
class Results:
    rows: list
    evidence: dict
    failed: Counter
    frag: list
    cache_payload: Counter


def _group(sim, topo, fabric, scenario, family, treatment, results, requests,
           identifier, roles, target):
    primary, secondary, dec, _ = roles
    group = f"g{identifier:02}"
    for dev in roles:
        topo.install_compute(sim, dev)
    sched = _background(sim, topo, fabric, scenario, roles, target)
    broker = ProposalBroker(sim, sched, policy_cost_ns=1000)
    routes = route_pair(fabric, primary, secondary, dec)
    scoped_resources = tuple(sorted({r for t in routes for leg in fabric.route(t).legs for r, _ in leg.demand}))
    cfg = PlacementConfig(unit_bytes=64*1024, recompute_ns=3_000_000)
    placer = TopologyPlacement(cfg) if treatment.flags.topology else BlindPlacement(cfg)
    profile = ReuseProfile(family.kv_ns, family.state_ns, family.kv_bytes, family.state_bytes)
    reuse = (JointReuse("local", mode=treatment.reuse_mode, profile=profile,
                        locations=(LocationCost("remote","ub0","out",setup_ns=22_000),))
             if treatment.flags.joint else IndependentReuse())
    a_policy = make_allocator(treatment.allocation,page_bytes=64)
    # Controlled treatments have the same arenas physically charged even
    # where the chosen policy cannot reach the remote reserve.
    capacity = {"local": 8192, "remote": 8192}
    if treatment.allocation == "scaleup":
        capacity["local"] = 16_384
    allocatable = capacity if treatment.allocation in ("lru","scaleup") else {"local":capacity["local"]}
    arena = AllocationArena(allocatable, {"kv":64,"state":96}, alignment=32,
                            lcm_limit=768, epoch=400_000, borrow_limit_bytes=2560)
    for side, n in capacity.items():
        sim.add_memory(f"p5:{group}:{side}", n)
    truth, bundles, operations = TruthState(), {}, {}
    pending_snapshots = set()
    for device in (primary, secondary):
        operations[device] = sim.Alloc(device,cfg.unit_bytes,64)
    def materialize(sid, full, local, remote):
        if sid in bundles:
            return
        left = _reserve_bundle(sim,truth,family,"local",dec,sid,full,local)
        bundles[sid] = (left,)
        results.cache_payload[dec] += full*family.kv_bytes + family.state_bytes
        if remote is not None:
            # Initial warm layout only. Cold continuation learns locally; it
            # never fabricates a remote replica or an uncharged cache copy.
            right = _reserve_bundle(sim,truth,family,"remote",secondary,sid,remote,remote)
            bundles[sid] += (right,)
            results.cache_payload[secondary] += remote*family.kv_bytes + family.state_bytes
    if scenario.warm:
        for sid in (0,1):
            # Public study setup, not a search of future arrivals in workload().
            base = scenario.prompt[0]
            materialize(sid,base//2,base//3,base*3//4)

    stream = f"{dec}:stream"
    origins = {"local": dec, "remote": secondary}
    def arrival(r: Request):
        row = dict(request_id=r.rid, arrival_ns=r.tick, input_tokens=r.tokens,
                   token_ticks_ns=[], status="pending", trace_source="synthetic",
                   ttft_target_ns=1_500_000, tpot_target_ns=150_000)
        evidence = dict(full_kv_hit_tokens=0, checkpoint_hit_tokens=0, recomputed_tokens=0)
        results.rows.append(row)
        results.evidence[r.rid] = evidence
        sim.record.emit(sim.now_ns,"request_arrival",request=r.rid,input_tokens=r.tokens)
        tier = a_policy.tier
        demand = api.AllocationDemand(r.kind,r.bytes,32)
        f = arena.stats(treatment.allocation,r.kind)
        results.frag.append((f.intra_unavailable_bytes,f.inter_unavailable_bytes,f.free_bytes))
        scratch = []
        handle = None

        def reject(reason):
            results.failed["allocation:"+reason] += 1
            row.update(status="rejected",finish_ns=sim.now_ns)

        def allocated(receipt, proposal):
            nonlocal handle
            if receipt.code is not Code.ACCEPTED or type(proposal) not in (Grant, ReclaimPlan):
                return reject(receipt.code.value)
            args = dict(align=demand.align,tick=sim.now_ns)
            old = arena.preview(treatment.allocation,r.rid,r.kind,r.bytes,**args)
            if not old.ok:
                arena.reserve(treatment.allocation,r.rid,r.kind,r.bytes,**args)
                return reject(old.reason)
            try:
                handle = sim.Alloc(f"p5:{group}:{old.domain}",r.bytes,demand.align)
            except MemoryError:
                return reject("physical_capacity")
            assert old == arena.reserve(treatment.allocation,r.rid,r.kind,r.bytes,**args)
            sim.record.emit(sim.now_ns,"p5_allocate",request=r.rid,domain=old.domain,
                            absolute_offset=old.offset,band_loan_B=old.borrowed_band_bytes)
            select_prefix()

        def select_prefix():
            tier = reuse.tier
            options, records = {}, []
            entries = ()
            scopes = {}
            if r.session in bundles:
                pair = bundles[r.session]
                if tier == "L3_full":
                    for b in pair:
                        if b.kv.prefix_id != b.state.prefix_id or b.checkpoint > r.replayable:
                            continue
                        truth.assert_ready((b.kv,b.state),owner=b.location)
                        options[b.location] = b
                    entries = global_ready(tier,"reuse",tuple(api.ReadyBundle(
                        k,v.checkpoint) for k,v in options.items()),input_tokens=r.tokens)
                    scopes["ready_prefixes"] = tuple(PrefixStatus(k,k,True) for k in options)
                else:
                    b = pair[0]
                    truth.assert_ready((b.kv,),owner="local")
                    options["local"] = b
                    compat = (b.kv.model_version,b.kv.layout_version,b.kv.prefix_id)
                    locality = topo.endpoints[dec].numa
                    records.append(LocalRecord(LocalReadyEntry("local",min(r.replayable,b.full)),
                                               "tenant",group,True,compat,b.kv.generation,locality))
                    entries = local_ready(tier,records,sharing_domain="tenant",instance=group,
                        input_tokens=r.tokens,compat_key=compat,generation=b.kv.generation,locality_domain=locality)
            mapping = {entry.bundle_id:entry.prefix_tokens for entry in entries}
            req = api.ArrivedRequest(r.rid,r.tick,r.tokens)
            def settled(receipt, plan):
                bid = plan.bundle_id if receipt.code is Code.ACCEPTED else None
                if receipt.code is not Code.ACCEPTED:
                    results.failed["reuse:"+receipt.code.value] += 1
                select_placement(options.get(bid), mapping.get(bid,0))
            broker.invoke(action="reuse",scope=Scope(bundles=frozenset(mapping)),generation=lambda:0,
                decide=lambda: reuse.select_prefix(req,entries,fabric.project(tier,(routes[1],)),
                    policy_view(sim,tier,role="reuse",scopes=scopes,allowed_global_bundles=entries)),
                apply=settled,request=r.rid)

        def select_placement(bundle, prefix):
            tier = placer.tier
            state = api.StateCandidate(r.rid+":history")
            deadline = api.StateDeadline(state.state_id,r.tick+row["ttft_target_ns"])
            allowed = routes if treatment.flags.topology else routes[:1]
            def decide():
                v = policy_view(sim,tier,role="placement",scopes=(
                    dict(traffic_resources=scoped_resources,inflight_resources=scoped_resources)
                    if treatment.flags.topology else {}))
                if treatment.flags.topology:
                    return placer.place((state,),(deadline,),fabric.project(tier,routes),v)
                return (TransferPlan((TransferEntry(state.state_id,routes[0]),))
                        if placer.default_candidates((state,),v) else TransferPlan())
            def accepted(receipt, plan):
                moves = plan.entries if receipt.code is Code.ACCEPTED else ()
                intents = []
                if moves:
                    t = moves[0].route_token
                    route = fabric.route(t)
                    intents.append(CopyIntent(api.CopyPlan(route.src,route.dst,cfg.unit_bytes,0,(),t,MODE),
                                              (operations[route.src],)))
                    sim.record.emit(sim.now_ns,"p5_placement",request=r.rid,source_choice=routes.index(t),
                        attribution="topology_policy" if treatment.flags.topology else "fixed_backend_default")
                if bundle is not None and bundle.location == "remote":
                    for n, h in ((bundle.full*family.kv_bytes,bundle.kv_mem),
                                 (family.state_bytes,bundle.state_mem)):
                        intents.append(CopyIntent(api.CopyPlan(origins["remote"],dec,n,0,(),routes[1],MODE),(h,)))
                if intents:
                    try:
                        scratch.append(sim.Alloc(dec,sum(i.plan.bytes for i in intents),64))
                    except MemoryError:
                        results.failed["transfer:destination_capacity"] += 1
                        return execute(0, (), True)
                    intents = [CopyIntent(i.plan,(*i.buffers,scratch[0])) for i in intents]
                def complete(ok, ready):
                    if not ok:
                        results.failed["transfer:not_ready"] += 1
                    execute(prefix if ok else 0, ready if ok else (), not (ok and bool(moves)))
                copy_handles = transfer_batch(sim,intents,finish=complete)
                for copied in copy_handles:
                    sim.record.emit(sim.now_ns,"p5_request_copy",request=r.rid,copy=copied)
            broker.invoke(action="place",scope=Scope(states=frozenset((state.state_id,)),
                routes=frozenset(allowed),state_route_pairs=frozenset((state.state_id,t) for t in allowed)),
                generation=lambda:0,decide=decide,apply=accepted,request=r.rid)

        def execute(prefix, ready, history_fallback):
            work = replay_work(r.tokens,prefix,joint=treatment.flags.joint)
            evidence.update(full_kv_hit_tokens=work.full_hit_tokens,checkpoint_hit_tokens=work.checkpoint_hit_tokens,
                recomputed_tokens=max(0,r.replayable-min(work.full_hit_tokens,work.checkpoint_hit_tokens)))
            prefill = 3000+profile.compute_ns(work)+(75_000 if history_fallback else 0)
            hbm = ((f"hbm:{dec}:read",1),(f"hbm:{dec}:shared",1))
            def decode():
                sim.device_op("p5_decode",claims=((stream,1),),compute_ns=19_000,
                              memory_bytes=4096,demand=hbm,request=r.rid,ready_copies=ready,
                              on_complete=token)
            def token(_):
                row["token_ticks_ns"].append(sim.now_ns)
                sim.record.emit(sim.now_ns,"token",request=r.rid,index=len(row["token_ticks_ns"])-1)
                if len(row["token_ticks_ns"]) < r.outputs:
                    decode()
                else:
                    row.update(status="completed",finish_ns=sim.now_ns)
                    for out in scratch:
                        sim.Free(out)
                    assert arena.release(r.rid)
                    sim.Free(handle)
                    # Cold-start cache becomes reusable only when an earlier
                    # session actually completed, never from future input.
                    if not scenario.warm and r.session not in bundles and r.session not in pending_snapshots:
                        limit = r.replayable
                        pending_snapshots.add(r.session)
                        def visible(_):
                            pending_snapshots.remove(r.session)
                            materialize(r.session,limit,max(1,limit*2//3),None)
                        sim.device_op("p5_checkpoint_publish",claims=((stream,1),),
                            memory_bytes=limit*family.kv_bytes+family.state_bytes,
                            demand=((f"hbm:{dec}:write",1),(f"hbm:{dec}:shared",1)),
                            request=r.rid,on_complete=visible)
            sim.device_op("p5_prefill",claims=((stream,1),),compute_ns=prefill,
                memory_bytes=max(1,work.full_recompute_tokens*family.kv_bytes + work.linear_recompute_tokens*32),
                demand=hbm,request=r.rid,ready_copies=ready,on_complete=lambda _:decode())
        broker.invoke(action="allocate",scope=Scope(state_kinds=frozenset(("kv","state"))),
            generation=lambda:0,decide=lambda: a_policy.allocate(demand,policy_view(sim,tier,role="allocation",
                scopes=dict(window_ns=50_000,page_bytes=64,generation=0,pools=(f"p5:{group}:local",)))),
            apply=allocated,request=r.rid)

    for r in requests:
        sim.schedule(r.tick,api.Phase.ADMISSION,lambda r=r:arrival(r))


def _actual_activation(sim):
    resources = {f"hbm:npu{i}:shared" for i in range(RANKS)}
    deltas = defaultdict(Counter)
    for e in sim.record.events:
        if e["event"] == "wire" and e["resource"] in resources:
            deltas[e["start_ns"]][e["resource"]] += 1
            deltas[e["tick_ns"]][e["resource"]] -= 1
    current = Counter()
    peak = 0
    for _, changes in sorted(deltas.items()):
        current.update(changes)
        peak = max(peak,sum(v>0 for v in current.values()))
    observed = sum(sim.record.resource_bytes.get(r,0)>0 for r in resources)
    cpu_ddr = sum(sim.record.resource_bytes.get(f"ddr:numa{i}:shared",0)>0 for i in range(GROUPS))
    if (observed,peak,cpu_ddr) != (RANKS,RANKS,GROUPS):
        raise AssertionError(f"inactive physical replay: {(observed,peak,cpu_ddr)}")
    return dict(active_hbm_ranks=observed,simultaneous_hbm_ranks=peak,active_ddr_domains=cpu_ddr)


def run_case(scenario, family, seed, treatment, *, output=None):
    start = perf_counter_ns()
    ws = workload(scenario,family,seed)
    profile_raw = files("superpod_sim.params").joinpath("atlas950-64.yaml").read_bytes()
    spec = dict(profile="atlas950-64",profile_sha256=sha256(profile_raw).hexdigest(),
                workload=[asdict(r) for r in ws],
                scenario=asdict(scenario),model_proxy=asdict(family),dtype="bfloat16",
                seed=seed,rank_count=RANKS,common_backend=MODE.value,
                base_capacity_B=[8192,8192],basis=BASIS)
    input_sha = _digest(spec)
    config = dict(spec, treatment=asdict(treatment), input_sha256=input_sha,
                  capacity_B=[16_384 if treatment.allocation=="scaleup" else 8192,8192],
                  cache_placement="colocated_same_cabinet",prefetch=False)
    sim = SimKernel(seed=seed,config=config)
    topology = build_topology("atlas950-64")
    fabric = FabricIssuer(sim,topology)
    roles = tuple(tuple(f"npu{i+j}" for j in range(4)) for i in range(0,RANKS,4))
    results = Results([],{},Counter(),[],Counter())
    for group, members in enumerate(roles):
        _group(sim,topology,fabric,scenario,family,treatment,results,
               (r for r in ws if r.group==group),group,members,roles[(group+1)%GROUPS][-1])
    built = perf_counter_ns()
    sim.run()
    ran = perf_counter_ns()
    assert_byte_conservation(sim)
    sim.resources.validate()
    activation = _actual_activation(sim)
    n_fail = sum(r["status"]=="rejected" for r in results.rows)
    # In this trace each request's prefill and token computations are serial
    # dependents. Use actual P1 intervals, never compute an additive P50/P99.
    starts = {}
    for e in sim.record.events:
        if e.get("request") not in results.evidence:
            continue
        if e["event"] in ("op_start","op_complete"):
            key = (e["request"],e["op"])
            if e["event"] == "op_start":
                starts[key] = e["tick_ns"]
            else:
                dest = results.evidence[e["request"]]
                dest["instance_ns"] = dest.get("instance_ns",0) + e["tick_ns"]-starts.pop(key)
    assert not starts
    frag = dict(within_subpool=(sum(x[0] for x in results.frag),sum(x[2] for x in results.frag)),
                between_bands=(sum(x[1] for x in results.frag),sum(x[2] for x in results.frag)))
    metrics = build_rows(results.rows,start_ns=0,end_ns=sim.now_ns,request_evidence=results.evidence,
        sim=sim,allocation=(n_fail,len(ws)),candidate_failures=results.failed,
        fragmentation=frag,memory_payload_bytes=results.cache_payload)
    metrics["activation"] = activation
    result = dict(scenario=scenario.name,model_proxy=family.name,seed=seed,label=treatment.label,
                  flags=asdict(treatment.flags),comparison=treatment.comparison,input_sha256=input_sha,
                  config_sha256=_digest(config),events_sha256=sim.record.events_hash(),metrics=metrics)
    measured = perf_counter_ns()
    if output is not None:
        sim.record.write(output)
        # Explicit canonical JSON contract (P1 config.json has its own serializer).
        _write(Path(output)/"experiment_config.json",config)
        _write(Path(output)/"experiment_metrics.json",metrics)
        _write(Path(output)/"evidence.json",{k:v for k,v in result.items() if k!="metrics"})
    done = perf_counter_ns()
    return result,dict(graph_and_workload_setup_ns=built-start,simulation_ns=ran-built,
                       verification_and_metrics_ns=measured-ran,serialization_ns=done-measured,
                       total_ns=done-start)


def choose_budget(pilot, max_wall_seconds):
    """Review plan, including the measured pilot and a wrapper write reserve."""
    if max_wall_seconds <= 0:
        raise ValueError("wall ceiling must be positive")
    timings = [i["total_ns"] for i in pilot["timing_samples"]]
    if not timings or set(r["seed"] for r in pilot["timing_samples"]) != set(SEEDS[:2]):
        raise ValueError("expect exactly the prescribed two unique pilot seeds")
    if pilot.get("seeds") != list(SEEDS[:2]):
        raise ValueError("pilot seed manifest mismatch")
    pilot_ns = pilot["total_ns"]
    typical = median(timings)
    bound = max(timings)*PLAN_SAFETY
    # 1 s or 2% of full throughput estimate, reserved for manifest/wrapper
    # overhead rather than charged within the timed simulations.
    base = len(FAMILIES)*len(TREATMENTS)
    attempts = []
    options = (
        (len(SCENARIOS),len(SEEDS),"full_scan_and_8_paired_seeds"),
        (CORE,len(SEEDS),"cut_scan_to_3_groups_before_cutting_seeds"),
        (CORE,4,"cut_seed_count_to_4_after_scan_cut"),
    )
    common = dict(pilot_seconds=pilot_ns/NS,pilot_median_seconds=typical/NS,
                  pilot_max_seconds=max(timings)/NS,safety_multiplier=PLAN_SAFETY,
                  max_wall_seconds=max_wall_seconds)
    for groups,seeds,decision in options:
        runs = groups*seeds*base
        full_ns = runs*bound
        overhead_ns = max(NS,full_ns//50)
        total_ns = pilot_ns+full_ns+overhead_ns
        attempts.append(dict(scan_groups=groups,paired_seeds=seeds,decision=decision,runs=runs,
                             full_estimate_seconds=full_ns/NS,wrapper_allowance_seconds=overhead_ns/NS,
                             total_estimate_seconds=total_ns/NS,estimate_seconds=total_ns/NS))
        if total_ns <= max_wall_seconds*NS:
            return dict(status="selected",selection=attempts[-1],attempted=attempts,**common)
    return dict(status="blocked_requires_wall_budget_review",selection=None,attempted=attempts,**common)


def pilot(output, max_wall_seconds=DEFAULT_REVIEW_SECONDS):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    begun = perf_counter_ns()
    timings, rows = [], []
    # Sample both family proxies, both treatment extremes, warm and cold;
    # measured cells include realistic disk serialization for cold-run planning.
    examples = (SCENARIOS[1],SCENARIOS[2])
    for scenario,family,seed,t in product(examples,FAMILIES,SEEDS[:2],(FACTORIAL[0],FACTORIAL[-1])):
        rel = Path("pilot")/scenario.name/family.name/str(seed)/t.label
        row,sample = run_case(scenario,family,seed,t,output=output/rel)
        sample.update(scenario=scenario.name,model_proxy=family.name,seed=seed,label=t.label)
        timings.append(sample)
        rows.append(dict(relative_dir=rel.as_posix(),**{k:v for k,v in row.items() if k!="metrics"}))
    plan = dict(schema_version=SCHEMA,basis=BASIS,seeds=list(SEEDS[:2]),cells=rows,
                timing_samples=timings,total_ns=perf_counter_ns()-begun,
                note="inclusive cold-start wall diagnostic; not part of canonical metrics")
    plan["decision"] = choose_budget(plan,max_wall_seconds)
    write_start = perf_counter_ns()
    _write(output/"pilot.json",plan)
    # Account for first serialization in the conservative budget receipt.
    plan["wrapper_and_serialization_ns"] = perf_counter_ns()-write_start
    plan["total_ns"] = perf_counter_ns()-begun
    plan["decision"] = choose_budget(plan,max_wall_seconds)
    _write(output/"pilot.json",plan)
    return plan


def full(output, *, max_wall_seconds=DEFAULT_REVIEW_SECONDS, measured_pilot=None):
    starts = perf_counter_ns()
    output = Path(output)
    if measured_pilot is None:
        measured_pilot = json.loads((output/"pilot.json").read_text(encoding="utf-8"))
    plan = choose_budget(measured_pilot,max_wall_seconds)
    _write(output/"wall_budget_decision.json",plan)
    if plan["selection"] is None:
        return dict(schema_version=SCHEMA,basis=BASIS,selection=plan,unsupported_axes=UNSUPPORTED,cells=[])
    chosen = plan["selection"]
    allowance = int(chosen["wrapper_allowance_seconds"]*NS)
    pilot_ns = measured_pilot["total_ns"]
    allowed_full_ns = int(max_wall_seconds*NS)-pilot_ns-allowance
    timings, rows = [], []
    variants = product(SCENARIOS[:chosen["scan_groups"]],FAMILIES,SEEDS[:chosen["paired_seeds"]],TREATMENTS)
    actual_status = "complete"
    for scenario,family,seed,t in variants:
        conservative_next = int(plan["pilot_max_seconds"]*PLAN_SAFETY*NS)
        if perf_counter_ns()-starts+conservative_next > allowed_full_ns:
            actual_status = "stopped_wall_ceiling_incomplete_do_not_compute_effects"
            break
        rel = Path("cells")/scenario.name/family.name/str(seed)/t.label
        row,sample = run_case(scenario,family,seed,t,output=output/rel)
        row["relative_dir"] = rel.as_posix()
        # Keep bounded memory and disk in the manifest; every request/resource
        # evidence row is available verbatim at the corresponding relative dir.
        row["metrics"] = {k:v for k,v in row["metrics"].items()
                          if k not in {"requests","resources","memory_at_end","unassigned_waits"}}
        row["detailed_metrics"] = (rel/"experiment_metrics.json").as_posix()
        rows.append(row)
        timings.append(dict(relative_dir=rel.as_posix(),**sample))
    manifest = dict(schema_version=SCHEMA,basis=BASIS,selection=plan,unsupported_axes=UNSUPPORTED,
                   status=actual_status,cells=rows)
    _write(output/"matrix.json",manifest)
    elapsed = perf_counter_ns()-starts
    _write(output/"timing_diagnostic.json",dict(
        total_ns=elapsed+pilot_ns,pilot_total_ns=pilot_ns,full_total_ns=elapsed,
        manifest_wrapper_overhead_ns=elapsed-sum(r["total_ns"] for r in timings),runs=timings,
        note="local inclusive wall diagnostic excluded from canonical case artifacts"))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--phase",choices=("pilot","full","both"),default="both")
    parser.add_argument("--max-wall-seconds",type=float,default=DEFAULT_REVIEW_SECONDS,
                        help="operational review ceiling, not a project budget (default 300 s)")
    args = parser.parse_args()
    pilot_data = None
    if args.phase in ("pilot","both"):
        pilot_data = pilot(args.output,args.max_wall_seconds)
        print(json.dumps(dict(pilot_runs=len(pilot_data["cells"]),**pilot_data["decision"])),flush=True)
    if args.phase in ("full","both"):
        manifest = full(args.output,max_wall_seconds=args.max_wall_seconds,measured_pilot=pilot_data)
        print(json.dumps(dict(status=manifest.get("status",manifest["selection"]["status"]),
                              cells=len(manifest["cells"]),basis=BASIS)),flush=True)
        if manifest.get("status") != "complete":
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
