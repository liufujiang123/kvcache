"""P5 reproducible lab-4 report and auditable slow-request evidence.

Only recorder activity is attributed to a request; concurrent shared wire
service is annotated as context, never assumed to block that particular
request. Optional external phase results remain separate from the lab sample.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..fabric.bandwidth import PROFILE_FILES
from ..metrics.rows import build_rows, fund_mapping_markdown
from ..runtime.serving import lab_smoke
from ..workload.synth import SynthConfig, generate_synthetic
from ..workload.trace import RequestSLO

T3_REVISION = "57d695d26cbe60b5f750d9c67272e7cf8b1affca"
T3_NOTES_SHA256 = "8fdf30eac7916893051ab0edc372940562dc8dc61f2e4c5f5dc7a6ffb768e633"
REGISTER_IDS = ("B4-02", "B4-03", "B4-04")
SCHEMA = "p5-lab4-report-v1"
CORE = frozenset({
    "events.jsonl", "config.json", "metrics.json", "metrics_rows.json",
    "requests.json", "resources.json", "trace.json", "hardware_profile.yaml",
    "slow_request.json", "run_config.json", "boundaries.json", "report.md",
    "fund_mapping.md", "reproduce.sh",
})
ADDENDA = {"matrix": "matrix_result.json", "holdout": "holdout_result.json",
           "calibration": "calibration_result.json", "effects": "effects_result.json"}
# This is an as-of-signed-checkout fallback, not a surrogate for decision 03.
_T3_EXCERPTS = (
    "| B4-02 | P4 trusted issuing/acting lives in the standalone P4 controlled replay, not in the unmodified P3 ServingRuntime. The unchanged P3 path is smoked separately; the P4 end-to-end path exercises policy, actual P1 transfers, publication before decode, and metrics. It is not P4 policy injection into the full P3 workload. |",
    "| B4-03 | Preseeded Full+Linear matrix. Coordinator/selector/alternative-pressure and prefetch cases are tested separately; matrix does not quantify these additional mechanisms or sparse-policy gains. |",
    "| B4-04 | Profile and workloads are synthetic; 10% hit-rate and 15% latency are project hypotheses for calibrated controlled evaluation, not simulator promises. No numerical-precision or 950 hardware claim. |",
)


def _digest(raw):
    return sha256(raw).hexdigest()


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write_json(path, obj):
    path.write_bytes(_json(obj) + b"\n")


def _read_json(path):
    return json.loads(path.read_bytes())


def _exact(x):
    return x.numerator if x.denominator == 1 else [x.numerator, x.denominator]


def _as_fraction(x):
    return Fraction(*x) if isinstance(x, (list, tuple)) else Fraction(x)


def boundary_register(decision_03=None):
    """Verbatim excerpts plus provenance. Presence of a file is not T4 approval."""
    if decision_03 is None:
        return {"source": "T3 checkout: superpod_sim/policies/P4_NOTES.md",
                "sha256": T3_NOTES_SHA256, "revision": T3_REVISION,
                "status": "provisional_decision_03_unavailable",
                "excerpts": dict(zip(REGISTER_IDS, _T3_EXCERPTS))}
    path = Path(decision_03)
    raw = path.read_bytes()
    lines = raw.decode("utf-8-sig").splitlines()
    excerpts = {}
    for identifier in REGISTER_IDS:
        prefix = re.compile(r"^\s*(?:\|\s*|[-*]\s+|\d+[.)、]\s*)?(?:\*\*|\x60)?"
                            + re.escape(identifier) + r"(?=\s|[：:|*\x60])")
        candidates = [i for i, line in enumerate(lines) if prefix.match(line)]
        if len(candidates) != 1:
            raise ValueError(f"03 must contain exactly one identifiable disposition for {identifier}")
        index = candidates[0]
        if lines[index].lstrip().startswith("|"):
            excerpts[identifier] = lines[index]
        else:
            # Preserve wrapped continuation lines, but never copy adjacent headings
            # or unrelated list entries merely because they follow this one.
            end = index + 1
            while end < len(lines) and lines[end].startswith(("  ", "\t")) and lines[end].strip():
                if any(re.match(r"\s*(?:[-*]\s+)?(?:\*\*)?" + code, lines[end])
                       for code in REGISTER_IDS):
                    break
                end += 1
            excerpts[identifier] = "\n".join(lines[index:end])
    return {"source": path.name, "sha256": _digest(raw),
            "status": "provided_decision_03_verbatim_not_release_verdict",
            "excerpts": excerpts}


def _resource_class(resource, known):
    if resource in known:
        return known[resource]
    if resource.endswith((":stream", ":cube", ":vector")):
        return "npu_execution_slot"
    if ":dma" in resource:
        return "transport_descriptor"
    if resource.startswith(("cpu:", "host:")):
        return "host_slot"
    return "slot_unclassified"


def explain_request(events, request, resources, *, lab4_collective_receipts=False):
    """Return indexed, addressable evidence for one completed request.

    The example has explicit per-request CPU/queue/operator records. For wire
    ownership, bind only structured pipeline_copy handles and the specifically
    versioned P3 lab4 collective record naming convention. Never infer from
    opaque route tokens or from matching times. For other HBM/DDR/
    port contention, report observed concurrent intervals with no attribution.
    """
    rid, arrival, finish = (request[k] for k in ("request_id", "arrival_ns", "finish_ns"))
    if request["status"] != "completed" or finish is None:
        raise ValueError("slow-request example must be terminal and complete")
    labels = {r["resource"]: r["kind"] for r in resources}
    owned = {r["handle"]: "explicit_pipeline_copy" for r in events
             if r["event"] == "pipeline_copy" and r.get("request") == rid}
    if lab4_collective_receipts:
        # P3 ServingRuntime._collectives writes the request ID + position +
        # layer + kind into the collective record ID. This extra join is
        # enabled ONLY for this known lab4 trace schema, not arbitrary IDs.
        collective = re.compile(re.escape(rid) + r":[0-9]+:[A-Za-z0-9_-]+:(?:tp|ep:[0-9]+)$")
        for r in events:
            if r["event"] == "collective_edge" and collective.fullmatch(r["collective"]):
                owned[r["copy"]] = "p3_serving_collective_receipt"
    # Bind flow IDs via the recorder's exact registered copy-flow name shape,
    # not via route tokens; names are used only in this offline diagnostic.
    def owner(flow):
        parent, sep, leg = flow.rpartition("/leg:")
        return parent if sep and leg.isdecimal() and parent in owned else None

    explicit_waits, milestones, owned_wire, copy_receipts = [], [], [], []
    waits_by_resource = defaultdict(list)
    contention = {}
    cpu = Counter()
    first = arrival + request["ttft_ns"]
    for number, row in enumerate(events, 1):  # exact 1-based line in canonical JSONL
        kind, tick = row["event"], row["tick_ns"]
        direct = row.get("request") == rid
        direct_pipeline = row.get("request") in owned
        if kind == "wait" and (direct or direct_pipeline):
            classes = {r: _resource_class(r, labels) for r in row["resources"]}
            detail = {"line": number, "stage": row["stage"], "start_ns": tick-row["wait_ns"],
                      "end_ns": tick, "wait_ns": row["wait_ns"], "resources": classes,
                      "scope": "request" if direct else owned[row["request"]]}
            explicit_waits.append(detail)
            for res in classes:
                if row["wait_ns"]:
                    waits_by_resource[res].append(row["wait_ns"])
        elif kind == "cpu_complete" and (direct or direct_pipeline):
            cpu[row["kind"]] += row["cpu_ns"]
        elif (direct and kind in {"request_arrival", "serving_handoff", "pd_payload_manifest",
                                  "decode_start", "request_finish", "token"}) or (
            row.get("handover") == rid and kind in {"pd_begin", "pd_waiting_ack",
                                                  "pd_committed", "pd_aborted"}
        ) or (kind == "serving_batch" and rid in row.get("requests", ())):
            milestones.append({"line": number, "tick_ns": tick, "event": kind})
        elif row.get("copy") in owned and kind in {"copy_submit", "copy_completed",
                                                  "copy_failed", "copy_cancelled", "fence"}:
            copy_receipts.append({"line": number, "copy": row["copy"], "tick_ns": tick,
                                  "event": kind, "scope": owned[row["copy"]]})
        elif kind == "wire":
            res = row["resource"]
            bound_copy = owner(row["flow"])
            if bound_copy is not None:
                owned_wire.append({"line": number, "resource": res, "direction": row["direction"],
                                   "plane": row["plane"], "flow": row["flow"],
                                   "start_ns": row["start_ns"], "end_ns": tick,
                                   "bytes": _exact(_as_fraction(row["bytes"])), "scope": owned[bound_copy]})
            lo, hi = max(arrival, row["start_ns"]), min(first, tick)
            if row["shared"] and lo < hi:
                key = res, row["direction"], row["plane"] or ""
                item = contention.setdefault(key, {"resource": res, "kind": labels.get(res),
                    "direction": row["direction"], "plane": row["plane"], "overlapping_records": 0,
                    "first_example_line": number, "first_overlap_ns": lo, "last_overlap_ns": hi})
                item["overlapping_records"] += 1
                item["last_overlap_ns"] = max(item["last_overlap_ns"], hi)
    largest = [{"resource": r, "kind": _resource_class(r, labels),
                "max_single_wait_ns": max(xs), "nonzero_wait_records": len(xs)}
               for r, xs in waits_by_resource.items()]
    largest.sort(key=lambda row: (-row["max_single_wait_ns"], row["resource"]))
    return {"request_id": rid, "arrival_ns": arrival, "first_token_ns": first,
            "finish_ns": finish, "ttft_ns": request["ttft_ns"],
            "selection": "highest_completed_request_ttft_then_id",
            "attribution_rule": "explicit request, pipeline-copy, or pinned P3 lab4 collective receipt; "
                                "shared wire overlap before first token is concurrent context, not cause",
            "direct_waits": explicit_waits, "resource_wait_maxima": largest,
            "direct_cpu_core_ns_by_kind": dict(sorted(cpu.items())), "milestones": milestones,
            "linked_copy_receipts": copy_receipts, "linked_copy_wire": owned_wire,
            "concurrent_wire_before_first_token": [contention[k] for k in sorted(contention)]}


def _capture_addenda(dest, provided):
    descriptions = {}
    for k, leaf in ADDENDA.items():
        src = provided.get(k)
        if src is None:
            descriptions[k] = {"status": "not_attached"}
        else:
            raw = Path(src).read_bytes()
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError(f"{k} result must be a JSON object")
            _json(data)  # Reject NaN/Infinity rather than snapshotting invalid evidence.
            dest.joinpath(leaf).write_bytes(raw)
            summaries = {}
            if k == "matrix":
                if isinstance(data.get("cells"), list):
                    summaries["cells"] = len(data["cells"])
                summaries["complete"] = data.get("status") == "complete"
            if k == "holdout":
                if isinstance(data.get("points"), list):
                    summaries["sensitivity_points"] = len(data["points"])
                if isinstance(data.get("rank_flips"), list):
                    summaries["observed_sign_flips"] = len(data["rank_flips"])
                bias = data.get("measured_bias")
                if isinstance(bias, dict) and type(bias.get("measured_rows")) is int:
                    summaries["measured_service_rows"] = bias["measured_rows"]
            if k == "calibration":
                summaries["provided_mode_is_calibrated"] = data.get("calibrated") is True
            descriptions[k] = {"status": "attached_not_independently_certified_by_lab4",
                               "file": leaf, "sha256": _digest(raw), "summary": summaries}
    return descriptions


def _report(run, stats, focus, boundaries):
    summary = stats["summary"]
    def value(v):
        if v is None:
            return "未采集/不适用"
        return str(_as_fraction(v))
    wait = focus["resource_wait_maxima"]
    lines = [
        "# P5 评测报告样例：lab-4",
        "",
        "**未校准的合成模拟；仅用于结构、因果追溯与趋势检验，不承诺部署收益。**",
        "",
        "这份样例使用未改动的 P3 ServingRuntime，不把 P4 独立 replay 当成 P3 策略注入。",
        "单机双端 HIXL #1033 批吞吐不是单次访问时延或跨柜 P99；1024 卡仅结构验证。",
        "10% 命中率、15% TTFT/TPOT 为相对受控基线的项目假设，非 simulator 自测目标。",
        "",
        "## T3 签核边界",
        f"来源：{boundaries['source']}（SHA-256：\x60{boundaries['sha256']}\x60）。",
    ]
    if boundaries["status"] == "provisional_decision_03_unavailable":
        lines += ["**03 签核原文未到位；暂列固定 T3 检查点原文，不视为 03 裁定，不放行最终闸门。**"]
    lines += ["", "下列摘录逐字保存；完整出处与状态见 \x60boundaries.json\x60。", "", "\x60\x60\x60text",
              *[boundaries["excerpts"][k] for k in REGISTER_IDS], "\x60\x60\x60", "",
              "## 观测配置与样本",
              f"- Profile：lab-4；seed：{run['seed']}；trace：synthetic；mode：explore。",
              f"- 预热：0 ns（不截取）；观测 [0, {stats['end_ns']}] ns；"
              f"完成/到达：{summary['status_counts'].get('completed', 0)}/{summary['requests']}。",
              f"- P1 配置 SHA-256：\x60{run['engine_config_sha256']}\x60；事件 SHA-256：\x60{run['events_sha256']}\x60。",
              "",
              "| 纳秒 | P50 | P99 | 样本数 |", "| --- | ---: | ---: | ---: |"]
    for key in ("ttft_ns", "tpot_ns", "itl_ns"):
        q = summary[key]
        lines.append(f"| {key} | {value(q['p50'])} | {value(q['p99'])} | {q['sample_count']} |")
    lines += ["", f"SLO 有效吞吐：{value(summary['slo_goodput_rps'])} req/s（精确值）；"
              f"单 token 完成：{summary['single_token_completed']}（不计入 TPOT）。",
              "物理链路、HBM、DDR 字节按资源/方向列在 \x60resources.json\x60；"
              "读、写及共享约束账不能相加后当成发送载荷。没有证据的命中、实际重算、"
              "分配失败率、碎片、有效 HBM 载荷利用及单位实例成本为 null，不补零。",
              "",
              "## 慢请求反查",
              f"按最长 TTFT 选取 \x60{focus['request_id']}\x60：TTFT {focus['ttft_ns']} ns。",
              "从 \x60slow_request.json\x60 的 line 字段回查 \x60events.jsonl\x60（1 起始）；"
              "请求范围内的 CPU/队列等待、已绑定 collective/pipeline 的逐端口与 HBM 服务、P/D 与 decode 里程碑单列，"
              "没有绑定的 HBM、DDR 或端口共享区间仅为同时发生的背景，不能断言是该请求的原因。",
              "不相加多个阶段的 P99，也不把多资源的重叠等待累加为关键路径。"]
    if wait:
        lines.append(f"最大一条已归属等待：\x60{wait[0]['resource']}\x60 "
                     f"{wait[0]['max_single_wait_ns']} ns。")
    lines += ["", "## 64 卡矩阵、校准和留出集", "这些是单独的证据，不是 lab-4 的结果。"]
    for k,v in run["addenda"].items():
        line = f"- {k}：{v.get('file', '未附结果')}"
        details = v.get("summary", {})
        if k == "matrix" and "cells" in details:
            line += f"；{details['cells']} 个单元；完成状态：{'完成' if details['complete'] else '未完成'}。"
        if k == "holdout" and "observed_sign_flips" in details:
            line += f"；检测到 {details['observed_sign_flips']} 处排序翻转；不声明硬件上的稳健胜出。"
            if details.get("measured_service_rows") == 0:
                line += "实测服务留出集为空：模拟−实测偏差及其可信区间未验证。"
        if k == "calibration" and not details.get("provided_mode_is_calibrated", False) and details:
            line += "；附录为探索模式，不是硬件校准。"
        lines.append(line)
    lines += ["", "## 复现与验收口径",
              "按 \x60reproduce.sh\x60 重放；\x60manifest.json\x60 记录逐文件哈希，"
              "另有原始硬件配置、生成的请求 trace 和隔离的校准输入记录。",
              "同模型、精度、预算、SLO、到达序列与观测窗口下才比较配对结果；"
              "相对变化只在基线非零时计算。报告样例不是实测校准，也不是 T4 放行。", "",
              fund_mapping_markdown()]
    return "\n".join(lines)


def _populate(dest, *, seed, decision_03, matrix, holdout, calibration, effects, source_revision):
    runtime = lab_smoke(seed=seed)
    sim = runtime.sim
    sim.record.write(dest)
    metrics = build_rows(runtime.result(), start_ns=0, end_ns=sim.now_ns, sim=sim)
    completed = [r for r in metrics["requests"] if r["status"] == "completed"]
    if not completed:
        raise ValueError("lab-4 did not produce a completed request")
    slow = min(completed, key=lambda req: (-req["ttft_ns"], req["request_id"]))
    focus = explain_request(sim.record.events, slow, metrics["resources"], lab4_collective_receipts=True)
    profile = files("superpod_sim.params").joinpath(PROFILE_FILES["lab-4"]).read_bytes()
    # Rebuild the exact input object represented in the P3 runtime config.
    schema = dict(sim.record.config["synthetic_trace"])
    for k in ("short_input_tokens", "long_input_tokens", "output_tokens", "agent_turns"):
        schema[k] = tuple(schema[k])
    schema["slo"] = RequestSLO(**schema["slo"])
    trace = asdict(generate_synthetic(SynthConfig(**schema)))
    if _digest(_json(trace)) != sim.record.config["trace_sha256"]:
        raise ValueError("reproduction input trace disagrees with P3 config")
    if _digest(profile) != sim.record.config["topology_sha256"]:
        raise ValueError("profile snapshot disagrees with P3 config")
    boundaries = boundary_register(decision_03)
    addenda = _capture_addenda(dest, dict(matrix=matrix, holdout=holdout, calibration=calibration, effects=effects))
    revision = source_revision
    if revision is not None and not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("source revision must be a complete Git SHA-1")
    run = dict(schema=SCHEMA, source_revision=revision, default_component_base_revision=T3_REVISION,
               seed=seed, profile="lab-4", trace_source="synthetic", mode="explore",
               hardware_calibrated=False, warmup_ns=0,
               observation={"start_ns": 0, "end_ns": sim.now_ns, "endpoint_inclusive": True},
               engine_config_sha256=sim.record.config_hash, events_sha256=sim.record.events_hash(),
               profile_sha256=_digest(profile), trace_sha256=_digest(_json(trace)),
               report_module_sha256=_digest(Path(__file__).read_bytes()),
               serving_path="P3 unchanged (no P4 policy injection)", p5_policy_comparison=None,
               addenda=addenda, final_gate_release=False)
    revision_arg = f" --source-revision {revision}" if revision else ""
    reproduction = f"""#!/bin/sh
set -eu
# Run from a clean checkout with Python >=3.11. Reproduces lab-4 engine/metric data.
# The defaults omit private 03 and optional external matrix/holdout/calibration results.
# For a whole-bundle hash match, supply the same --decision-03 / --matrix /
# --holdout / --calibration / --effects sources (hashes in run_config.json and boundaries.json).
python -m pip install './superpod_sim[test]'
OUT="${{1:?usage: sh reproduce.sh EMPTY_OUTPUT_DIR [optional-report-arguments...]}}"
shift
python -m superpod_sim.experiments.report lab4 --output "$OUT" --seed {seed}{revision_arg} "$@"
python -m superpod_sim.experiments.report verify "$OUT"
"""
    dest.joinpath("hardware_profile.yaml").write_bytes(profile)
    for name,data in (("trace.json", trace), ("requests.json", metrics["requests"]),
                      ("resources.json", metrics["resources"]), ("metrics_rows.json", metrics),
                      ("slow_request.json", focus), ("run_config.json", run),
                      ("boundaries.json", boundaries)):
        _write_json(dest / name, data)
    dest.joinpath("fund_mapping.md").write_text(fund_mapping_markdown(), encoding="utf-8")
    dest.joinpath("report.md").write_text(_report(run, metrics, focus, boundaries), encoding="utf-8")
    dest.joinpath("reproduce.sh").write_text(reproduction, encoding="utf-8")
    manifest = {"schema": SCHEMA,
                "files": {p.name: {"sha256": _digest(p.read_bytes()), "bytes": p.stat().st_size}
                          for p in sorted(dest.iterdir())}}
    _write_json(dest / "manifest.json", manifest)
    verify_bundle(dest)
    return manifest


def write_lab4_report(output, *, seed=43, decision_03=None, matrix=None, holdout=None,
                      calibration=None, effects=None, source_revision=None):
    """Generate a report in a new or empty directory without partial results."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("report output must be a new or empty directory")
    with TemporaryDirectory(prefix=".p5-report-", dir=dest.parent) as work:
        staged = Path(work) / "report"
        staged.mkdir()
        out = _populate(staged, seed=seed, decision_03=decision_03,
                        matrix=matrix, holdout=holdout, calibration=calibration, effects=effects,
                        source_revision=source_revision)
        staged.rename(dest)
    return out


def verify_bundle(directory):
    """Verify the artifact inventory plus cross-reference hashes and evidence."""
    source = Path(directory)
    manifest = _read_json(source / "manifest.json")
    entries = manifest["files"]
    names = set(entries)
    if manifest["schema"] != SCHEMA or not CORE <= names or names - CORE - set(ADDENDA.values()):
        raise ValueError("incomplete or unsafe artifact inventory")
    for name, desc in entries.items():
        path = source / name
        if path.is_symlink():
            raise ValueError(f"unexpected symlink: {name}")
        raw = path.read_bytes()
        if desc != {"sha256": _digest(raw), "bytes": len(raw)}:
            raise ValueError(f"artifact digest mismatch: {name}")
    run, config = (_read_json(source / n) for n in ("run_config.json", "config.json"))
    if config["seed"] != run["seed"] or _digest(_json(config["config"])) != config["sha256"] or (
        config["sha256"] != run["engine_config_sha256"]
    ):
        raise ValueError("engine configuration digest cross-reference mismatch")
    event_raw = (source / "events.jsonl").read_bytes()
    event_zero = json.loads(event_raw.split(b"\n", 1)[0])
    if event_zero.get("event") != "config" or event_zero.get("config") != config["config"] or (
        event_zero.get("hash") != config["sha256"] or event_zero.get("seed") != config["seed"]
        or run["events_sha256"] != _digest(event_raw)
    ):
        raise ValueError("canonical events/config cross-reference mismatch")
    if _digest(_json(_read_json(source / "trace.json"))) != run["trace_sha256"] or (
        run["trace_sha256"] != config["config"]["trace_sha256"]
    ) or entries["hardware_profile.yaml"]["sha256"] != run["profile_sha256"] or (
        run["profile_sha256"] != config["config"]["topology_sha256"]
    ):
        raise ValueError("profile/trace reproduction hash mismatch")
    for k, path in ADDENDA.items():
        recorded = run["addenda"][k]
        if recorded.get("file") != (path if path in names else None) or (
            path in names and recorded.get("sha256") != entries[path]["sha256"]
        ):
            raise ValueError("supplementary evidence hash mismatch")
    metrics = _read_json(source / "metrics_rows.json")
    if any(metrics[k] != _read_json(source / f"{k}.json") for k in ("requests", "resources")):
        raise ValueError("request/resource metrics cross-reference mismatch")
    completed = [row for row in metrics["requests"] if row["status"] == "completed"]
    if not completed:
        raise ValueError("missing completed request for attribution")
    slow = min(completed, key=lambda req: (-req["ttft_ns"], req["request_id"]))
    audit = explain_request([json.loads(line) for line in event_raw.splitlines()],
                            slow, metrics["resources"], lab4_collective_receipts=True)
    if audit != _read_json(source / "slow_request.json"):
        raise ValueError("slow-request evidence disagrees with canonical event lines")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="cmd")
    lab = sub.add_parser("lab4", help="write a synthetic lab-4 report bundle")
    lab.add_argument("--output", type=Path, required=True)
    lab.add_argument("--seed", type=int, default=43)
    lab.add_argument("--decision-03", type=Path, help="approved original, optional for provisional report")
    lab.add_argument("--source-revision")
    for key in ADDENDA:
        lab.add_argument("--" + key, type=Path)
    verify = sub.add_parser("verify", help="verify report inventory and evidence digests")
    verify.add_argument("directory", type=Path)
    args = vars(parser.parse_args())
    cmd = args.pop("cmd")
    result = write_lab4_report(**args) if cmd == "lab4" else verify_bundle(**args)
    print(json.dumps({"schema": result["schema"], "checked_files": len(result["files"])},
                     sort_keys=True))


if __name__ == "__main__":
    main()
