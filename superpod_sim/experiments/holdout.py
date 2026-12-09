"""Independent P5 service holdout and physics-backed ranking sensitivity.

Synthetic stress points are not measurements. Both recovery arms see the
same current, legal Full+Linear boundaries and use the same P1 model, trace,
capacity and numerical-coverage contract. The comparison isolates a policy
choice: insist on local state, or prefer the longest reachable joint hit.
It does not evaluate the aggregate P4 strategy or prove hardware performance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.resources import files
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from random import Random
import re
from statistics import fmean
from types import MappingProxyType

from ..fabric.bandwidth import load_profile
from ..frozen.engine_api import ArrivedRequest, CopyMode, CopyPlan, Phase, ReadyBundle
from ..frozen.views import PrefixStatus
from ..metrics.rows import build_rows
from ..policies.gateway import FabricIssuer
from ..policies.reuse_joint import JointReuse, LocationCost, ReuseProfile, common_boundaries, replay_work
from ..simkernel.invariants import assert_byte_conservation
from ..simkernel.kernel import SimKernel
from ..topology.generator import build_topology
from .calibrate import load_calibration, settings_sha256


SCHEMA = "p5-service-holdout-v1"
PROFILE = "atlas950-64"
ARMS = ("local_short", "longest_legal")
PARAMETERS = (4_000_000_000, 16_000_000_000, 64_000_000_000)
SEEDS = tuple(range(43, 51))
METRICS = (
    "ttft_p50_ns", "ttft_p99_ns", "tpot_p50_ns", "tpot_p99_ns",
    "restore_payload_B", "source_ub_egress_B",
)
# A bootstrap over eight paired trials measures simulation sampling uncertainty
# only. It does not cover evidence, topology or operator-model uncertainty.
PRIMARY = "ttft_p99_ns"


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    family: str
    input_tokens: int
    local: int
    remote: int
    kv_per_token: int
    checkpoint_bytes: int
    source: str
    decoder: str
    neighbour: str
    load: str
    background_bytes: int
    arrival_gap_ns: int
    replay_ns: tuple[int, int]

    @property
    def shape(self):
        return self.family, self.input_tokens, self.kv_per_token, self.checkpoint_bytes

    @property
    def location(self):
        return self.source, self.decoder


# Reserved fit-side cells are partition definitions, not claims of measured
# training. Their shapes, routes and load labels must not enter service holdout.
FIT_DESIGN = (
    Case("reserved_fit_1", "FullLinear-A", 1024, 256, 768, 768, 65536,
         "npu0", "npu1", "npu2", "idle-short", 0, 450_000, (85, 45)),
    Case("reserved_fit_2", "FullLinear-B", 1536, 256, 1024, 1024, 32768,
         "npu2", "npu3", "npu4", "serial-uniform", 0, 550_000, (95, 55)),
)
HOLDOUT = (
    Case("heldout_A_mixed", "FullLinear-A", 2048, 512, 1728, 1024, 131072,
         "npu8", "npu21", "npu22", "PD-restore-with-EP-like-egress", 4 * 2**20,
         390_000, (85, 45)),
    Case("heldout_B_burst", "FullLinear-B", 3072, 768, 2432, 1024, 65536,
         "npu32", "npu47", "npu48", "burst-PD-with-EP-like-egress", 8 * 2**20,
         505_000, (95, 55)),
)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return sha256(_json(value).encode()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _split(fit, holdout):
    for dimension in ("name", "shape", "location", "load"):
        if {getattr(c, dimension) for c in fit} & {getattr(c, dimension) for c in holdout}:
            raise ValueError(f"training/holdout overlap: {dimension}")


def _profile(bw):
    base = load_profile(PROFILE, mode="explore")
    params = dict(base.parameters)
    # An explicit synthetic bottleneck: keep the same topology and hardware
    # memory/CPU budget, vary the actual P1 per-port service, not an estimated
    # latency, a vendor peak rate, or an HIXL batch-rate-to-P99 conversion.
    entry = params["ub_port_payload_rate"]
    params["ub_port_payload_rate"] = replace(
        entry, value=bw, bounds=None, source="P5 synthetic sensitivity intervention")
    return replace(base, parameters=MappingProxyType(params))


def _trace(case, seed):
    rng = Random(seed)
    # All trace data shared by the two arms. A burst is rare variation in
    # interarrival times, not a second stream secretly changed by treatment.
    tick, result = 80_000, []
    for i in range(12):
        tick += (case.arrival_gap_ns // 5 if i % 4 == 1 and "burst" in case.load
                 else case.arrival_gap_ns) + rng.randrange(0, 60_000)
        result.append((f"r{i}", tick, 2 + rng.randrange(4), rng.randrange(90, 111)))
    return tuple(result)


def run_arm(case, bv, seed, arm, *, output=None):
    if arm not in ARMS or type(bv) is not int or bv <= 0:
        raise ValueError("unknown arm or nonpositive UB service")
    trace = _trace(case, seed)
    params = dict(ub_port_payload_rate_Bps=bv)
    settings = dict(schema=SCHEMA, case=asdict(case), profile=PROFILE, ub=params,
                    dtype="synthetic-bf16", mode=CopyMode.REGISTERED_ASYNC.value)
    settings_digest = settings_sha256(json.loads(_json(settings)))
    paired = dict(settings, trace=trace, seed=seed, calibrated=False,
                  quality="identical_logical_output_coverage_no_numeric_model_run",
                  profile_sha256=sha256(files("superpod_sim.params").joinpath(
                      f"{PROFILE}.yaml").read_bytes()).hexdigest())
    fingerprint = _hash(paired)
    config = dict(paired, arm=arm, paired_config_sha256=fingerprint, settings_sha256=settings_digest)
    sim, topology = SimKernel(seed=seed, config=config), build_topology(_profile(bv))
    source, target, neighbour = case.source, case.decoder, case.neighbour
    target_slots = topology.install_compute(sim, target)["stream"]
    scheduler = topology.install_compute(sim, topology.endpoints[target].numa)["scheduler"]
    fabric = FabricIssuer(sim, topology)
    mode = CopyMode.REGISTERED_ASYNC
    carrier = fabric.install(source, target, mode, plane="ub0", registered=True)
    contention = fabric.install(source, neighbour, mode, plane="ub0", registered=True)
    out_port = topology.internal_port_pair(source, "ub0")[0].name
    bytes_kv, bytes_state = case.remote * case.kv_per_token, case.checkpoint_bytes
    remote_backing = sim.Alloc(source, bytes_kv + bytes_state, 64)
    sim.Alloc(target, case.local * case.kv_per_token + bytes_state, 64)
    # Same warm objects and resource capacity in both arms; reserve maximal
    # staging up-front for comparability. Pins below prevent reuse in flight.
    destination = {rid: sim.Alloc(target, bytes_kv + bytes_state, 64)
                   for rid, *_ in trace}
    known = tuple(ReadyBundle(name, b) for name, cover in (("local", case.local), ("remote", case.remote))
                  for b in common_boundaries((cover,), ((cover,),), max_prefix=case.input_tokens))
    if len(known) != 2:
        raise AssertionError("fixture has no certified local and remote boundary")
    statuses = (PrefixStatus("local", target, True), PrefixStatus("remote", source, True))
    params = ReuseProfile(*case.replay_ns, case.kv_per_token, case.checkpoint_bytes)
    locations = (LocationCost(source, "ub0", "out"),) if arm == "longest_legal" else ()
    selector = JointReuse(local_location=target, mode="longest", profile=params, locations=locations)
    hits, rows, restored_bytes = {}, [], 0
    background = []

    def inject():
        h = sim.CopyAsync(CopyPlan(source, neighbour, case.background_bytes, 0, (), contention, mode))
        background.append(h)

    def arrival(rid, at, output_tokens, noise):
        row = dict(request_id=rid, arrival_ns=at, input_tokens=case.input_tokens,
                   token_ticks_ns=[], status="pending", ttft_target_ns=5_000_000,
                   tpot_target_ns=500_000, trace_source="synthetic")
        rows.append(row)
        sim.record.emit(at, "request_arrival", request=rid, input_tokens=case.input_tokens)

        def decide():
            view = sim.view("L3_full", generation=0, window_ns=100_000,
                            ready_prefixes=statuses, traffic_resources=(out_port,))
            return selector.select_prefix(ArrivedRequest(rid, at, case.input_tokens), known,
                                          fabric.project("L3_full", (carrier,)), view).bundle_id

        def after_decision(_, choice):
            nonlocal restored_bytes
            if choice == "remote":
                handle = sim.CopyAsync(CopyPlan(source, target, bytes_kv + bytes_state, 0, (), carrier, mode))
                sim.protect_copy_buffers(handle, (remote_backing, destination[rid]))
                sim.record.emit(sim.now_ns, "holdout_restore_submit", request=rid, copy=handle)

                def fenced(_):
                    nonlocal restored_bytes
                    restored_bytes += bytes_kv + bytes_state
                    sim.Publish(handle)
                    prefill(case.remote, (handle,))

                sim.OnComplete(handle, fenced)
            else:
                prefill(case.local if choice == "local" else 0, ())

        def prefill(boundary, handles):
            work = replay_work(case.input_tokens, boundary, joint=True)
            replay_ticks = 8_000 + (params.compute_ns(work) * noise + 99) // 100
            hits[rid] = dict(full_kv_hit_tokens=boundary, checkpoint_hit_tokens=boundary,
                             recomputed_tokens=max(0, case.remote - boundary))
            sim.record.emit(sim.now_ns, "holdout_restore_ready", request=rid, boundary=boundary,
                            restore_handles=handles)

            def token(_):
                row["token_ticks_ns"].append(sim.now_ns)
                sim.record.emit(sim.now_ns, "token", request=rid, index=len(row["token_ticks_ns"]) - 1)
                if len(row["token_ticks_ns"]) < output_tokens:
                    decode()
                else:
                    row.update(status="completed", finish_ns=sim.now_ns)
                    sim.Free(destination[rid])

            def decode():
                sim.device_op("holdout_decode", claims=((target_slots, 1),), compute_ns=30_000,
                              memory_bytes=max(256, case.input_tokens * 4), demand=demands,
                              request=rid, ready_copies=handles, on_complete=token)

            demands = ((f"hbm:{target}:read", 1), (f"hbm:{target}:shared", 1))
            sim.device_op("holdout_prefill", claims=((target_slots, 1),), compute_ns=replay_ticks,
                          memory_bytes=max(256, work.full_recompute_tokens * case.kv_per_token),
                          demand=demands, request=rid, ready_copies=handles, on_complete=lambda _: decode())

        sim.call_policy(scheduler, decide, request=rid, cost_ns=3_000, on_complete=after_decision)

    for i, (rid, at, out, noise) in enumerate(trace):
        if i % 4 == 0 and case.background_bytes:
            sim.schedule(at - 45_000, Phase.ADMISSION, inject)
        sim.schedule(at, Phase.ADMISSION, lambda r=rid, t=at, o=out, x=noise: arrival(r, t, o, x))
    sim.run()
    if len(rows) != len(trace) or any(r["status"] != "completed" for r in rows):
        raise AssertionError("holdout has incomplete requests; do not compare biased completed-only ranks")
    assert_byte_conservation(sim)
    sim.resources.validate()
    metrics = build_rows(rows, start_ns=0, end_ns=sim.now_ns, request_evidence=hits, sim=sim,
                         memory_payload_bytes={source: bytes_kv + bytes_state,
                                               target: case.local * case.kv_per_token + bytes_state})
    summary = metrics["summary"]
    egress = sim.record.resource_bytes[out_port]
    values = {f"{metric}_{quantile}_ns": _as_float(summary[f"{metric}_ns"][quantile])
              for metric in ("ttft", "tpot") for quantile in ("p50", "p99")}
    values.update(restore_payload_B=restored_bytes, source_ub_egress_B=int(egress))
    if egress != restored_bytes + len(background) * case.background_bytes:
        raise AssertionError("source injection byte count must include both restore and background")
    if output is not None:
        dest = Path(output)
        sim.record.write(dest)
        _write(dest / "request_rows.json", rows)
        _write(dest / "holdout_metrics.json", metrics)
    return dict(case=case.name, ub_port_payload_rate_Bps=bv, seed=seed, arm=arm,
                paired_config_sha256=fingerprint, settings_sha256=settings_digest,
                config_sha256=sim.record.config_hash,
                canonical_sha256=sim.record.events_hash(), requests=len(rows), metrics=values,
                artifacts=None if output is None else "/".join(Path(output).parts[-4:]))


def _as_float(x):
    return x[0] / x[1] if isinstance(x, list) else float(x)


def _bootstrap(values, *, resamples=2_000):
    if not values:
        return None
    mean = fmean(values)
    if len(values) < 2:
        return dict(mean=mean, ci95=None, pairs=len(values))
    # Stable independent analysis seed; pair is the entire session/workload
    # trial. Bootstrapping individual tokens would be pseudoreplication.
    rng = Random(9301)
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return dict(mean=mean, ci95=[samples[int((resamples - 1) * .025)],
                                 samples[int((resamples - 1) * .975)]], pairs=len(values))


def paired_effects(left, right):
    if not left or set(left) != set(right):
        raise ValueError("need complete identical seed pairs")
    seeds = sorted(left)
    if any(left[s]["paired_config_sha256"] != right[s]["paired_config_sha256"] for s in seeds):
        raise ValueError("seed, trace, settings, profile, quality and budgets must match")
    return {
        m: dict(absolute=_bootstrap([right[s]["metrics"][m] - left[s]["metrics"][m] for s in seeds]),
                relative_percent=_bootstrap([
                    100 * (right[s]["metrics"][m] - left[s]["metrics"][m]) / left[s]["metrics"][m]
                    for s in seeds
                ]) if all(left[s]["metrics"][m] != 0 for s in seeds) else None)
        for m in METRICS
    }


def ranking_flips(points, *, metric=PRIMARY):
    results = []
    for a, b in combinations(sorted(points, key=lambda p: (p["case"], p["ub_port_payload_rate_Bps"])), 2):
        if a["case"] != b["case"]:
            continue
        astat, bstat = (x["effects"][metric]["absolute"] for x in (a, b))
        if astat["mean"] * bstat["mean"] >= 0:
            continue
        def sign(x):
            ci = x["ci95"]
            return (1 if ci[0] > 0 else -1 if ci[1] < 0 else 0) if ci else 0
        results.append(dict(case=a["case"], metric=metric,
                            low_Bps=a["ub_port_payload_rate_Bps"], high_Bps=b["ub_port_payload_rate_Bps"],
                            low_effect=astat, high_effect=bstat,
                            opposite_ci_signs=sign(astat) * sign(bstat) < 0))
    return results


def measured_bias(observed, runs, *, calibration_evidence=None):
    """Compare exact matched service trials with separately supplied board evidence.

    This is optional. Inputs are matched at the named arm + seed + settings.
    Synthetic output cannot be retyped as observed by copying its records;
    external provenance is required but the simulator cannot authenticate it.
    """
    missing = dict(status="no_measured_service_holdout", summary=None,
                   bias_ci95=None, measured_rows=0,
                   note="No board-service TTFT/TPOT/flow evidence; HIXL batch seeds are not this data.")
    if observed is None:
        return missing
    if (type(observed) is not dict or observed.get("schema") != "p5-measured-service-v1"
            or observed.get("evidence_kind") != "measured_service"
            or not isinstance(observed.get("source"), str) or not observed["source"].strip()
            or not isinstance(observed.get("board"), str) or not observed["board"].strip()
            or not isinstance(observed.get("software_version"), str) or not observed["software_version"].strip()):
        raise ValueError("measured service provenance is required; HIXL/P2 batch curves cannot be used")
    cases, fingerprints = observed.get("fit_case_ids"), observed.get("fit_settings_sha256")
    digest_pattern = re.compile(r"[a-f0-9]{64}")
    if (type(cases) is not list or type(fingerprints) is not list
            or any(type(v) is not str or not v for v in cases)
            or any(type(v) is not str or not digest_pattern.fullmatch(v) for v in fingerprints)):
        raise ValueError("declare fit_case_ids and fit_settings_sha256 explicitly")
    evidence = calibration_evidence or {}
    fit_cases = set(cases) | set(evidence.get("fit_case_ids", ()))
    fit_digests = set(fingerprints) | set(evidence.get("fit_settings_sha256", ()))
    indexed = {(x["case"], x["ub_port_payload_rate_Bps"], x["seed"], x["arm"]): x for x in runs}
    seen, residuals = set(), {}
    records = observed.get("observations")
    if type(records) is not list or not records:
        raise ValueError("measured manifest needs nonempty observations")
    for x in records:
        key = (x["case"], x["ub_port_payload_rate_Bps"], x["seed"], x["arm"])
        if key in seen or key not in indexed:
            raise ValueError(f"duplicate or unmatched board trial {key}")
        seen.add(key)
        modeled = indexed[key]
        digest = x["paired_config_sha256"]
        settings_digest = x.get("settings_sha256")
        raw_digest = x.get("raw_measurement_sha256")
        if (digest != modeled["paired_config_sha256"] or key[0] in fit_cases
                or settings_digest != modeled["settings_sha256"] or settings_digest in fit_digests):
            raise ValueError(f"board trial mismatch or fit/holdout leakage for {key}")
        if type(raw_digest) is not str or not digest_pattern.fullmatch(raw_digest):
            raise ValueError("require a SHA256 of the original measured artifact")
        data = x["metrics"]
        if (type(data) is not dict or set(data) != set(METRICS)
                or any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in data.values())):
            raise ValueError("require complete finite nonnegative measured latency/flow metrics")
        group = (*key[:2], key[3])
        for m in METRICS:
            residuals.setdefault(group, {}).setdefault(m, []).append(modeled["metrics"][m] - data[m])
    if any((*k[:3], other) not in seen for k in seen for other in ARMS):
        raise ValueError("require board observations for both arms of each measured seed")
    groups = [
        dict(case=case, ub_port_payload_rate_Bps=rate, arm=arm,
             metrics={m: dict(bias=_bootstrap(vals), observed_residual_range=[min(vals), max(vals)])
                      for m, vals in values.items()})
        for (case, rate, arm), values in sorted(residuals.items())
    ]
    return dict(status="paired_board_observations_supplied", source=observed["source"], board=observed["board"],
                software_version=observed["software_version"], artifact_sha256=_hash(observed),
                measured_rows=len(seen), summary=groups,
                note="Bias = simulated minus observed; groups kept separate; unobserved settings are not validated.")


def _markdown(report):
    lines = ["# P5 服务 holdout 与排序灵敏度", "",
             "合成 Full+Linear；实际 P1 调度、搬运、fence、decode 出 token。比较本地短前缀与最长可达合法前缀，"
             "不是整套策略的胜率结论，也不是 950 实测。", "",
             "每个 seed 使用同一组请求、到达、质量口径、状态预算和硬件拓扑。"
             "95% 区间按成对 seed（整条 trace）bootstrap；不是硬件误差区间。"
             "每个样本先算请求级 P50/P99，表中比较的是 trial 分位数的配对差，未相加阶段 P99。", "",
             "| 留出场景 | UB 端口 B/s | TTFT P99 差 ns（最长−本地） | 95% 区间 ns |",
             "|---|---:|---:|---|"]
    for x in report["points"]:
        r = x["effects"][PRIMARY]["absolute"]
        ci = "缺独立 trial" if r["ci95"] is None else f"[{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]"
        lines.append(f"| {x['case']} | {x['ub_port_payload_rate_Bps']} | {r['mean']:.1f} | {ci} |")
    lines += ["", "## 排序翻转", ""]
    for r in report["rank_flips"]:
        lines.append(f"- {r['case']}: {r['low_Bps']:,} → {r['high_Bps']:,} B/s，"
                     f"差值 {r['low_effect']['mean']:.1f} → {r['high_effect']['mean']:.1f} ns；"
                     f"{'两侧区间异号' if r['opposite_ci_signs'] else '至少一侧区间含零/缺失'}。")
    if not report["rank_flips"]:
        lines.append("- 已运行范围内未检出点估计翻转；不等价于实机稳健。")
    lines += ["", "## 校准偏差", ""]
    if report["measured_bias"]["summary"] is None:
        lines.append("缺真实服务 holdout，硬件偏差及其区间均不可估（JSON 中为 null）。"
                     "HIXL 批吞吐不作 TTFT/TPOT 或跨柜 P99 观察值。")
    else:
        lines.append(f"外部测量：{report['measured_bias']['source']}。误差为模拟−实测；"
                     "逐场景、参数、策略及指标的残差范围和区间见 JSON。")
    lines += ["", "**结论：不声称稳健胜出或硬件收益。**", "",
              "复现：`python -m superpod_sim.experiments.holdout --output <目录>`。"
              "逐个 trial 的原始事件、资源账、请求、配置及 SHA256 由 holdout.json 索引。", ""]
    return "\n".join(lines)


def run_holdout(output, *, seeds=SEEDS, parameters=PARAMETERS, observations=None, measured_fit=None):
    _split(FIT_DESIGN, HOLDOUT)
    seeds, parameters = tuple(sorted(seeds)), tuple(sorted(parameters))
    if (not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds)
            or not parameters or len(set(parameters)) != len(parameters)
            or any(type(n) is not int or n <= 0 for n in parameters)):
        raise ValueError("use nonempty distinct seeds and positive UB service rates")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    points, runs = [], []
    for case in HOLDOUT:
        for rate in parameters:
            grouped = {}
            for arm in ARMS:
                grouped[arm] = {s: run_arm(case, rate, s, arm,
                                           output=output / case.name / str(rate) / str(s) / arm)
                                for s in seeds}
                runs.extend(grouped[arm].values())
            points.append(dict(case=case.name, ub_port_payload_rate_Bps=rate,
                               effects=paired_effects(*(grouped[arm] for arm in ARMS))))
    flips = ranking_flips(points)
    fit_evidence = load_calibration(PROFILE, mode="explore", measured_path=measured_fit).evidence()
    report = dict(schema=SCHEMA, source_kind="synthetic_parameter_sensitivity_not_hardware",
                  primary_metric=PRIMARY, arm_order=ARMS, seeds=seeds, parameters_Bps=parameters,
                  partitions=dict(fit_registry="reserved_only_no_service_fitting",
                                  fit_cases=[asdict(c) for c in FIT_DESIGN],
                                  holdout_cases=[asdict(c) for c in HOLDOUT],
                                  loaded_fit_metadata=fit_evidence),
                  interval_method="95% percentile bootstrap of per-seed paired trial differences; "
                                  "not hardware error; no multiple-comparison adjustment",
                  points=points, runs=runs, rank_flips=flips,
                  robust_win=False, robustness_reason="ranking_changes_with_assumed_service_rate" if flips
                  else "synthetic_finite_sweep_does_not_establish_hardware_robustness",
                  measured_bias=measured_bias(observations, runs, calibration_evidence=fit_evidence))
    _write(output / "holdout.json", report)
    (output / "holdout.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--ub-rates", nargs="+", type=int, default=PARAMETERS)
    parser.add_argument("--observations", type=Path,
                        help="separate p5-measured-service-v1 board manifest (never HIXL data)")
    parser.add_argument("--measured-fit", type=Path,
                        help="optional calibration registry for fit/holdout overlap detection; "
                             "does not replace synthetic sensitivity assumptions")
    args = parser.parse_args()
    observed = None if args.observations is None else json.loads(args.observations.read_text(encoding="utf-8"))
    report = run_holdout(args.output, seeds=args.seeds, parameters=args.ub_rates,
                         observations=observed, measured_fit=args.measured_fit)
    print(_json(dict(cells=len(report["points"]), runs=len(report["runs"]),
                     rank_flips=len(report["rank_flips"]), measured_bias=report["measured_bias"]["status"])))


if __name__ == "__main__":
    main()
