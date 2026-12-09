from hashlib import sha256
import json

from superpod_sim.experiments import matrix as m


def test_seed_really_changes_fixed_work_and_keeps_all_rank_groups():
    spec, family = m.SCENARIOS[0], m.FAMILIES[0]
    a = m.workload(spec, family, 43)
    assert a == m.workload(spec, family, 43)
    b = m.workload(spec, family, 71)
    assert [(r.tick, r.tokens, r.session) for r in a] != [(r.tick, r.tokens, r.session) for r in b]
    assert len({r.rid for r in a}) == len(a) == 64
    assert len({r.group for r in a}) == 16
    assert all(r.replayable < r.tokens and r.kind in {"kv","state"} for r in a)


def test_budget_charges_pilot_and_cuts_scan_groups_before_seeds():
    # Candidate choices are 5x8, 3x8, 3x4, or block.
    # candidate choices are exactly 5x8, 3x8, 3x4, or block; same factors survive.
    pilot = dict(seeds=list(m.SEEDS[:2]),total_ns=6*m.NS,
                 timing_samples=[dict(seed=seed,total_ns=m.NS//4) for seed in m.SEEDS[:2]])
    opts = m.choose_budget(pilot,10**4)
    top=opts["selection"]["total_estimate_seconds"]
    assert opts["selection"]["scan_groups"] == 5
    assert opts["selection"]["paired_seeds"] == 8
    second=m.choose_budget(pilot,top-1)
    assert second["selection"]["scan_groups"] == 3
    assert second["selection"]["paired_seeds"] == 8
    third=m.choose_budget(pilot,second["selection"]["total_estimate_seconds"]-1)
    assert third["selection"]["scan_groups"] == 3
    assert third["selection"]["paired_seeds"] == 4
    floor=third["selection"]
    assert abs(floor["total_estimate_seconds"]-floor["full_estimate_seconds"]
               -floor["wrapper_allowance_seconds"]-6)<1e-8
    assert m.choose_budget(pilot,floor["total_estimate_seconds"]-1)["selection"] is None


def test_same_seed_same_input_different_factor_preserves_full_raw_evidence(tmp_path):
    spec,family = m.SCENARIOS[2],m.FAMILIES[1]
    off,_ = m.run_case(spec,family,43,m.FACTORIAL[0],output=tmp_path/"off")
    on,timing = m.run_case(spec,family,43,m.FACTORIAL[-1],output=tmp_path/"on")
    repeat,_ = m.run_case(spec,family,43,m.FACTORIAL[-1],output=tmp_path/"repeat")
    assert off["input_sha256"] == on["input_sha256"] and off["events_sha256"] != on["events_sha256"]
    assert on == repeat
    for case,r in (("off",off),("on",on)):
        out=tmp_path/case
        assert r["metrics"]["activation"] == dict(active_hbm_ranks=64,simultaneous_hbm_ranks=64,
                                                   active_ddr_domains=16)
        assert r["metrics"]["allocation"]["attempts"] == 64
        assert r["events_sha256"] == sha256((out/"events.jsonl").read_bytes()).hexdigest()
        assert r["config_sha256"] == sha256((out/"experiment_config.json").read_bytes()).hexdigest()
        assert json.loads((out/"metrics.json").read_text())["resource_bytes"]
        assert json.loads((out/"experiment_metrics.json").read_text()) == r["metrics"]
        raw = (out/"events.jsonl").read_text()
        events = tuple(map(json.loads,raw.splitlines()))
        assert any(e["event"] == "op_complete" and e["op"]=="p5_checkpoint_publish" for e in events)
        numas = {e["resource"].split(":")[1] for e in events
                 if e["event"] == "wire" and e["resource"].startswith("ddr:")}
        assert len(numas)==16
        assert "total_ns" not in r
    assert sum(v for k,v in timing.items() if k!="total_ns")==timing["total_ns"]
    assert timing["graph_and_workload_setup_ns"]>0


def test_cutoff_returns_blocked_without_running_any_cell(tmp_path, monkeypatch):
    monkeypatch.setattr(m,"run_case",lambda *a,**kw: (_ for _ in ()).throw(AssertionError("over-budget run")))
    pilot=dict(seeds=list(m.SEEDS[:2]),total_ns=10*m.NS,
               timing_samples=[dict(seed=seed,total_ns=m.NS) for seed in m.SEEDS[:2]])
    report=m.full(tmp_path,max_wall_seconds=10,measured_pilot=pilot)
    assert report["cells"] == []
    decision=json.loads((tmp_path/"wall_budget_decision.json").read_text())
    assert decision["status"]=="blocked_requires_wall_budget_review"
