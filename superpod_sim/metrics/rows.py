"""P4 replay metrics; engine receipts, not policy predictions.

基金口径映射表（模拟趋势，不承诺）:

申报量                         | 字段/单位与分母
-------------------------------|-----------------------------------------------
命中率提升 ≥10%（项目假设）    | hits[kind].request_mean_ratio；每请求实际复用 token / 输入 token，然后按请求等权；三类不相加。另列 token 加权值；基线非零才算相对提升，同时另报百分点，立项冻结口径。
TTFT/TPOT P50、P99 下降 ≥15%   | summary.ttft_ns/tpot_ns，完成请求 nearest rank；TPOT 是每请求首末输出间隔 / (输出数−1)，单 token 独列；ITL 是相邻 token 间隔的样本分布，不代替 TPOT。
有效吞吐、可承载并发不降低     | slo_goodput_rps / slo_goodput_output_tps：窗内双 SLO 完成请求/其输出 token 除以窗秒数。max_observed_concurrency 是实际在系统内的请求，不等于 SLO 下的最大可承载并发；后者需要负载扫描。
HBM 利用、状态回取、存储开销   | resources 为物理资源/方向/平面的实际服务字节、相对于配置有效服务率的利用率；有向读写与共享控制器分别列，禁止合计为逻辑回取量。memory_at_end 明确区分预留与活分配；effective_payload_utilization 需唯一有效载荷证据，不拿占用代替。
分配失败率、子池内/带间碎片    | failed/attempts；各自 scope 的 unusable_free_bytes / total_free_bytes，针对同一 demand/对齐方式的同口径快照，分母为零记 null。两类不得相加。
实际重算、候选失效、排队       | recomputed_tokens 只计实际执行并完成的重算工作；可含多次重放，不从候选补算长度推导。candidate_failures 按实际拒绝原因；request.waits 保留资源和阶段，不把并行等待累加成关键路径。
单任务成本不恶化               | cost_token_instance_seconds=(输入+实际输出 token)×可归因实例秒；缺少实例账即 null，不用端到端时长冒充独占时间。不同货币价格/能耗需另行采集。

Pairs must fix model, precision, resource budgets, scenario/profile, trace,
SLO, cold/warm state, observation convention and seed. Keep real and synthetic
traces, calibrated and assumed parameters, separate. Claims require paired
trials, target hardware and holdouts, not a single simulated 64-card sweep.
No P4 value claims calibrated hardware performance. Exact quantities serialize
as a JSON integer when integral, otherwise [numerator, denominator]; unknown is
null. This makes replay equality independent of floating point and input order.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction
import json

NS = 1_000_000_000
HITS = ("full_kv_hit_tokens", "checkpoint_hit_tokens", "sparse_index_hit_tokens")
COUNTERS = HITS + ("recomputed_tokens", "instance_ns")


def _uint(x, label, *, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return x


def _label(x, field):
    if not isinstance(x, str) or not x:
        raise ValueError(f"{field} must be a nonempty string")
    return x


def _exact(x):
    if x is None:
        return None
    if not isinstance(x, (int, Fraction)) or isinstance(x, bool):
        raise TypeError("expected exact integer or Fraction")
    return x.numerator if x.denominator == 1 else [x.numerator, x.denominator]


def _ratio(n, d):
    return _exact(Fraction(n, d)) if d else None


def _quantiles(xs):
    xs = sorted(xs)
    def rank(q):
        return _exact(xs[(len(xs) * q + 99) // 100 - 1]) if xs else None
    return {"sample_count": len(xs), "p50": rank(50), "p99": rank(99)}


def _pair(value, smaller, bigger, ratio_name):
    if value is None:
        return {smaller: None, bigger: None, ratio_name: None}
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"expected ({smaller}, {bigger})")
    a, b = (_uint(x, name) for x, name in zip(value, (smaller, bigger)))
    if a > b:
        raise ValueError(f"{smaller} exceeds {bigger}")
    return {smaller: a, bigger: b, ratio_name: _ratio(a, b)}


def _resource_rows(sim, elapsed, memory_payload_bytes):
    # The recorder has monotonically increasing whole-run totals, not arbitrary
    # window differences. Never normalize a full ledger with a subwindow.
    rec = sim.record
    grouped = defaultdict(dict)
    for (rid, activity, direction, plane), amount in rec.resource_traffic.items():
        band = sim.resources.bandwidth[rid]
        if (direction, plane) != (band.direction, band.plane) or amount < 0:
            raise ValueError("traffic resource metadata/debit mismatch")
        grouped[rid][_label(activity, "traffic kind")] = amount
    if not (set(rec.resource_bytes) | set(grouped)) <= set(sim.resources.bandwidth):
        raise ValueError("unregistered resource debit")
    rows = []
    for rid, band in sorted(sim.resources.bandwidth.items()):
        amount = rec.resource_bytes.get(rid, 0)
        kinds = grouped.get(rid, {})
        if sum(kinds.values()) != amount:
            raise ValueError("physical resource and traffic-class debits disagree")
        rate = _uint(band.capacity_Bps, "effective service B/s", minimum=1)
        budget = rate * elapsed
        if amount * NS > budget:
            raise ValueError("actual service exceeds integrated configured capacity")
        rows.append(dict(resource=rid, kind=band.kind, direction=band.direction, plane=band.plane,
                         bytes=_exact(amount), by_activity={k: _exact(v) for k, v in sorted(kinds.items())},
                         configured_service_Bps=rate, service_utilization=_ratio(amount * NS, budget)))
    memory = []
    payload = {} if memory_payload_bytes is None else memory_payload_bytes
    if not isinstance(payload, Mapping) or set(payload) - set(sim.resources.memory):
        raise ValueError("useful payload supplied for unknown pool")
    for rid, pool in sorted(sim.resources.memory.items()):
        live = sum(a.size for a in pool.allocations.values())
        free = pool.capacity - pool.reserved - live
        if min(live, free, pool.reserved) < 0:
            raise ValueError("invalid physical occupancy")
        useful = payload.get(rid)
        if useful is not None:
            _uint(useful, "unique useful payload")
            if useful > live:
                raise ValueError("unique useful payload exceeds live physical allocation")
        memory.append(dict(pool=rid, capacity_bytes=pool.capacity, reserved_bytes=pool.reserved,
                           live_allocated_bytes=live, free_bytes=free,
                           live_allocated_ratio=_ratio(live, pool.capacity),
                           useful_unique_payload_bytes=useful,
                           effective_payload_utilization=None if useful is None else _ratio(useful, pool.capacity)))
    return rows, memory


def _waits(rows):
    return sorted((dict(stage=_label(row["stage"], "wait stage"),
                        wait_ns=_uint(row["wait_ns"], "wait_ns"),
                        resources=sorted(row["resources"])) for row in rows),
                  key=lambda row: (row["stage"], row["wait_ns"], row["resources"]))


def build_rows(request_rows, *, start_ns, end_ns, request_evidence=None, sim=None,
               fragmentation=None, allocation=None, candidate_failures=None, memory_payload_bytes=None):
    """Produce JSON-ready metrics for a closed, complete measurement interval.

    Rows are P3 result() dictionaries (or its documented request/time fields).
    Inputs must already describe this run: no automatic warmup truncation.
    With a kernel pass its *full* interval [0, sim.now_ns]; ledgers include both
    endpoints. Pass no sim if physical evidence is unavailable. An explicit
    zero is observed; missing per-request counters are not filled with zero.
    request_evidence is keyed by request_id, with optional nonnegative integer
    full_kv_hit_tokens, checkpoint_hit_tokens, sparse_index_hit_tokens,
    recomputed_tokens and instance_ns. Hit token counts are *executed/used*
    per class, not proposed, and not duplicated across layers or shards.
    instance_ns is exclusive or explicitly apportioned actual occupancy summed
    across instances, never raw batch wall time replicated per request. Optional
    memory_payload_bytes maps physical pools to end-of-run unique useful live
    bytes (exclude padding, metadata, dead replicas; count shared bytes once).
    Never infer useful bytes from allocation sizes.
    """
    _uint(start_ns, "start_ns")
    _uint(end_ns, "end_ns")
    if start_ns > end_ns:
        raise ValueError("reversed measurement window")
    elapsed = end_ns - start_ns
    if sim is not None and (start_ns != 0 or end_ns != sim.now_ns):
        raise ValueError("whole-run kernel ledger requires [0, sim.now_ns]")
    evidence = {} if request_evidence is None else request_evidence
    if not isinstance(evidence, Mapping):
        raise TypeError("request_evidence must be keyed by request ID")
    frag = {} if fragmentation is None else fragmentation
    if not isinstance(frag, Mapping) or set(frag) - {"within_subpool", "between_bands"}:
        raise ValueError("unknown fragmentation scope")
    reasons = None if candidate_failures is None else {
        _label(k, "candidate failure"): _uint(v, k) for k, v in sorted(candidate_failures.items())
    }
    allocation_stats = _pair(allocation, "failed", "attempts", "failure_rate")
    frag_stats = {k: _pair(frag.get(k), "unusable_free_bytes", "total_free_bytes", "ratio")
                  for k in ("within_subpool", "between_bands")}
    seen, sources, requests = set(), set(), []
    latencies, tpots, intervals = [], [], []
    hit_counts = {k: [] for k in HITS}
    recomputes, costs = [], []
    status_counts, concurrent_changes = Counter(), Counter()
    good_requests = good_tokens = singles = completed_tokens = 0
    for row in sorted(request_rows, key=lambda r: r["request_id"]):
        rid = _label(row["request_id"], "request_id")
        if rid in seen:
            raise ValueError("duplicate request ID")
        seen.add(rid)
        sources.add(row.get("trace_source"))
        if sources - {"synthetic", "real", None} or len(sources) > 1:
            raise ValueError("do not pool different or unlabeled trace sources")
        arrival = _uint(row["arrival_ns"], "arrival_ns")
        input_tokens = _uint(row["input_tokens"], "input_tokens", minimum=1)
        ticks = tuple(_uint(t, "token tick") for t in row["token_ticks_ns"])
        if not start_ns <= arrival <= end_ns or any(a > b for a,b in zip(
                (arrival,) + ticks, ticks + (end_ns,))):
            raise ValueError("request/token timeline outside window or out of order")
        if "emitted_tokens" in row and _uint(row["emitted_tokens"], "emitted_tokens") != len(ticks):
            raise ValueError("emitted token count disagrees with timestamps")
        ttft_target = _uint(row["ttft_target_ns"], "ttft_target_ns", minimum=1)
        tpot_target = _uint(row["tpot_target_ns"], "tpot_target_ns", minimum=1)
        status = _label(row["status"], "request status")
        status_counts[status] += 1
        completed = status == "completed"
        if completed and not ticks:
            raise ValueError("completed requests must emit at least one token")
        finish = row.get("finish_ns")
        if finish is None and completed:
            finish = ticks[-1]  # Token boundary when no later finish record is supplied.
        if finish is not None:
            _uint(finish, "finish_ns")
            if not (ticks[-1] if ticks else arrival) <= finish <= end_ns:
                raise ValueError("finish outside request lifetime")
        concurrent_changes[arrival] += 1
        if finish is not None:
            concurrent_changes[finish] -= 1
        ttft = ticks[0] - arrival if ticks else None
        itls = [b-a for a,b in zip(ticks, ticks[1:])]
        tpot = Fraction(sum(itls), len(itls)) if itls else None
        met = completed and ttft <= ttft_target and (tpot is None or tpot <= tpot_target)
        if completed:
            latencies.append(ttft)
            completed_tokens += len(ticks)
            if tpot is None:
                singles += 1
            else:
                tpots.append(tpot)
                intervals.extend(itls)
        if met:
            good_requests += 1
            good_tokens += len(ticks)
        ev = evidence.get(rid, {})
        if not isinstance(ev, Mapping) or set(ev) - set(COUNTERS):
            raise ValueError("unknown request evidence field")
        measured = {}
        for k in COUNTERS:
            v = ev.get(k)
            measured[k] = None if v is None else _uint(v, k)
        for k in HITS:
            v = measured[k]
            if v is not None:
                if v > input_tokens:
                    raise ValueError("per-class hit exceeds input tokens")
                hit_counts[k].append((v, input_tokens))
        rec = measured["recomputed_tokens"]
        if rec is not None:
            recomputes.append(rec)
        duration = measured["instance_ns"]
        cost = None if duration is None else Fraction((input_tokens + len(ticks)) * duration, NS)
        if cost is not None:
            costs.append(cost)
        requests.append(dict(request_id=rid, arrival_ns=arrival, finish_ns=finish, status=status,
                             trace_source=row.get("trace_source"), input_tokens=input_tokens,
                             emitted_tokens=len(ticks), ttft_ns=ttft, tpot_ns=_exact(tpot),
                             itl_ns=itls, ttft_target_ns=ttft_target, tpot_target_ns=tpot_target,
                             slo_met=bool(met), **measured,
                             hit_ratios={k: _ratio(measured[k],input_tokens) if measured[k] is not None
                                         else None for k in HITS},
                             waits=None if sim is None else _waits(sim.record.requests.get(rid, ())),
                             cost_token_instance_seconds=_exact(cost)))
    if set(evidence) - seen:
        raise ValueError("evidence supplied for unknown request")
    n = len(requests)
    hits = {}
    for k,pairs in hit_counts.items():
        all_known = bool(n) and len(pairs) == n
        hits[k] = dict(observed_requests=len(pairs), total_requests=n,
                       reused_tokens=sum(a for a,_ in pairs) if all_known else None,
                       request_mean_ratio=_exact(sum((Fraction(a,b) for a,b in pairs),Fraction()) / n)
                       if all_known else None,
                       token_weighted_ratio=_ratio(sum(a for a,_ in pairs),sum(b for _,b in pairs))
                       if all_known else None)
    active = peak = 0
    for _, delta in sorted(concurrent_changes.items()):
        active += delta
        peak = max(peak, active)
    if sim is None and memory_payload_bytes is not None:
        raise ValueError("useful memory evidence requires a physical pool ledger")
    resources, memory = (None, None) if sim is None else _resource_rows(sim, elapsed, memory_payload_bytes)
    return dict(schema="p4-metrics-v1", basis="simulation_only_not_hardware_calibrated",
                start_ns=start_ns, end_ns=end_ns, observation_ns=elapsed,
                trace_source=next(iter(sources), None), requests=requests, resources=resources,
                memory_at_end=memory,
                cpu_ns_by_kind=None if sim is None else dict(sorted(sim.record.cpu_ns_by_kind.items())),
                # Batch/collective queue IDs not matching a request are preserved, not
                # silently discarded nor charged in full to every member of a batch.
                unassigned_waits=None if sim is None else {
                    k: _waits(v) for k,v in sorted(sim.record.requests.items()) if k not in seen
                },
                allocation=allocation_stats, fragmentation=frag_stats, candidate_failures=reasons,
                hits=hits, summary=dict(requests=n, status_counts=dict(sorted(status_counts.items())),
                       single_token_completed=singles, ttft_ns=_quantiles(latencies),
                       tpot_ns=_quantiles(tpots), itl_ns=_quantiles(intervals),
                       slo_met=good_requests, slo_attainment=_ratio(good_requests,n),
                       slo_goodput_rps=_ratio(NS*good_requests,elapsed),
                       slo_goodput_output_tps=_ratio(NS*good_tokens,elapsed),
                       completed_output_tps=_ratio(NS*completed_tokens,elapsed),
                       max_observed_concurrency=peak,
                       recomputed_observed_requests=len(recomputes),
                       recomputed_tokens=sum(recomputes) if n and len(recomputes)==n else None,
                       cost_observed_requests=len(costs),
                       mean_cost_token_instance_seconds=_exact(sum(costs,Fraction()) / n)
                       if n and len(costs)==n else None))


def canonical_bytes(rows):
    """Canonical artifact bytes; no timestamps, host-local paths or wall clock."""
    return (json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def fund_mapping_markdown():
    """A renderable standalone copy of the metric/acceptance mapping."""
    start = __doc__.index("基金口径映射表")
    end = __doc__.index("\n\nPairs must", start)
    return ("# " + __doc__[start:end].rstrip() + "\n\n"
            "基线与优化必须固定模型、精度、计算/存储资源、请求分布与 SLO，"
            "使用相同的 seed、冷/热状态、预热与观测窗口。相对增益以非零基线为分母；"
            "多次成对试验按会话/试验报告不确定性。真实与合成 trace、实测与假设参数分开。"
            "模拟趋势，不承诺实机验收收益。\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export the P4 metric-to-fund-criteria mapping")
    parser.add_argument("--fund-mapping", action="store_true", required=True)
    parser.parse_args()
    print(fund_mapping_markdown(), end="")
