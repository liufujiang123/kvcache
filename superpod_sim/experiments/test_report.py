"""P5 report reproducibility and evidence boundary tests."""
from hashlib import sha256
import json

import pytest

from superpod_sim.experiments.report import (CORE, REGISTER_IDS, T3_REVISION, boundary_register, explain_request,
                     verify_bundle, write_lab4_report)


def test_decision_extracts_verbatim_not_a_release(tmp_path):
    source = tmp_path / "03_T3验收签核.md"
    lines = ("| B4-02 | 原文不可改写。 |", "- **B4-03**：逐项确认。",
             "   继续此条。", "B4-04：仅模拟趋势。")
    raw = ("# 原文\n\n" + "\n".join(lines) + "\n").encode()
    source.write_bytes(raw)
    reg = boundary_register(source)
    assert reg["sha256"] == sha256(raw).hexdigest()
    assert reg["excerpts"] == dict(zip(REGISTER_IDS, (lines[0], "\n".join(lines[1:3]), lines[-1])))
    assert reg["status"] == "provided_decision_03_verbatim_not_release_verdict"
    source.write_text("B4-02：只有一条。", encoding="utf-8")
    with pytest.raises(ValueError, match="B4-03"):
        boundary_register(source)


def test_current_checkout_notes_are_pinned_distinct_from_decision_03():
    reg = boundary_register()
    assert reg["revision"] == T3_REVISION
    assert reg["status"] == "provisional_decision_03_unavailable"
    assert tuple(reg["excerpts"]) == REGISTER_IDS
    assert all(reg["excerpts"][k].startswith(f"| {k} | ") for k in REGISTER_IDS)


def test_attribution_uses_only_owned_receipts_never_overlap_as_cause():
    row = dict(request_id="r", arrival_ns=0, finish_ns=12, ttft_ns=10, status="completed")
    resources = [{"resource": "ub:port", "kind": "ub"}, {"resource": "hbm:read", "kind": "hbm"}]
    raw = [
        dict(event="pipeline_copy", tick_ns=1, request="r", handle="copy:3"),
        dict(event="wait", tick_ns=3, wait_ns=2, request="r", resources=["cpu:numa:submit"], stage="cpu"),
        dict(event="wire", tick_ns=5, start_ns=2, resource="ub:port", shared=True, direction="out",
             plane="ub1", flow="copy:999/leg:0", bytes=13, token="r"),
        dict(event="wire", tick_ns=6, start_ns=3, resource="hbm:read", shared=True, direction="read",
             plane=None, flow="copy:3/leg:0", bytes=[13,2]),
        dict(event="collective_edge", tick_ns=7, collective="r:8:full:tp", copy="copy:4"),
        dict(event="wire", tick_ns=9, start_ns=8, resource="ub:port", shared=False, direction="out",
             plane="ub0", flow="copy:4/leg:0", bytes=8),
        dict(event="wait", tick_ns=10, wait_ns=2, request="copy:4", resources=["npu0:dma"], stage="copy"),
    ]
    explain = explain_request(raw, row, resources)
    assert [x["line"] for x in explain["direct_waits"]] == [2]
    assert [x["line"] for x in explain["linked_copy_wire"]] == [4]
    assert explain["linked_copy_wire"][0]["bytes"] == [13,2]
    assert {x["first_example_line"] for x in explain["concurrent_wire_before_first_token"]} == {3,4}
    pinned = explain_request(raw, row, resources, lab4_collective_receipts=True)
    assert [x["line"] for x in pinned["linked_copy_wire"]] == [4,6]
    assert pinned["direct_waits"][-1]["scope"] == "p3_serving_collective_receipt"


def test_lab_bundle_reproduces_and_detects_tampering(tmp_path):
    m, h = (tmp_path / name for name in ("matrix.json", "holdout.json"))
    m.write_text('{"cells":[{}],"status":"complete"}', encoding="utf-8")
    h.write_text('{"rank_flips":[{}],"measured_bias":{"measured_rows":0}}', encoding="utf-8")
    a,b = tmp_path / "a",tmp_path / "b"
    a.mkdir()  # Existing empty output is supported.
    x = write_lab4_report(a, seed=43, matrix=m, holdout=h)
    assert CORE | {"matrix_result.json", "holdout_result.json"} == set(x["files"])
    assert x == verify_bundle(a)
    assert x == write_lab4_report(b, seed=43, matrix=m, holdout=h)
    content = (a / "report.md").read_text(encoding="utf-8")
    assert all(k in content for k in ("未校准", "不放行最终闸门", "非 simulator 自测目标",
                                     "不相加多个阶段的 P99", "1 处排序翻转", "偏差及其可信区间未验证"))
    slow = json.loads((a/"slow_request.json").read_bytes())
    assert slow["ttft_ns"] > 0
    assert any(row["resource"].startswith("hbm:") for row in slow["linked_copy_wire"])
    assert any(row["kind"]=="host_slot" for row in slow["resource_wait_maxima"])
    with pytest.raises(ValueError, match="new or empty"):
        write_lab4_report(a)
    (a/"resources.json").write_text("[]\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_bundle(a)
