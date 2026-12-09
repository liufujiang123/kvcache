"""P3 smoke through the entry point users run, including cross-process replay."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def _launch(destination: Path, hash_seed: str):
    repo = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-m", "superpod_sim.runtime.serving",
         "--seed", "43", "--output", str(destination)],
        cwd=repo,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    payload = (destination / "events.jsonl").read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    assert rows and all(type(r["tick_ns"]) is int for r in rows)
    assert rows[0]["event"] == "config"
    assert any(r["event"] == "cpu_complete" for r in rows)
    assert any(r["event"] == "copy_completed" for r in rows)
    assert any(r["event"] == "wire" and r.get("plane") is not None for r in rows)
    artifacts = {name: json.loads((destination / (name + ".json")).read_text(encoding="utf-8"))
                 for name in ("requests", "summary", "metrics", "config")}
    summary = artifacts["summary"]
    requests = artifacts["requests"]
    assert summary["trace_source"] == "synthetic" and summary["open_loop"]
    assert summary["numerical_model_execution"] is False
    assert summary["completed"] == summary["requests"] == len(requests) > 0
    assert summary["canonical_sha256"] == hashlib.sha256(payload).hexdigest()
    remote = 0
    for request in requests:
        request_id = request["request_id"]
        tokens = [r["tick_ns"] for r in rows if r["event"] == "token"
                  and r.get("request") == request_id]
        assert tokens == request["token_ticks_ns"]
        assert request["ttft_ns"] == tokens[0] - request["arrival_ns"]
        assert request["tpot_ns"] == (
            (tokens[-1] - tokens[0]) / (len(tokens) - 1) if len(tokens) > 1 else None
        )
        if request["prefill_instance"] != request["decode_instance"]:
            remote += 1
            # Index ordering, not just tick equality, establishes publication causality.
            committed = [i for i, r in enumerate(rows)
                         if r["event"] == "pd_committed" and r.get("handover") == request_id]
            decodes = [i for i, r in enumerate(rows)
                       if r["event"] == "decode_start" and r.get("request") == request_id]
            assert len(committed) == 1 and committed[0] < decodes[0]
    assert 0 < remote < len(requests)
    return payload


def test_lab_entrypoint_is_byte_identical_across_python_hash_seeds(tmp_path):
    first = _launch(tmp_path / "first", "1")
    second = _launch(tmp_path / "second", "171")
    assert first == second
    assert hashlib.sha256(first).digest() == hashlib.sha256(second).digest()


def test_future_trace_and_recorded_output_do_not_change_first_policy_input():
    from dataclasses import fields, replace

    from superpod_sim.frozen.engine_api import ArrivedRequest, RestorePlan
    from superpod_sim.frozen.views import L3Full
    from superpod_sim.runtime.serving import Instance, ServingRuntime
    from superpod_sim.simkernel.kernel import SimKernel
    from superpod_sim.topology.generator import build_topology
    from superpod_sim.workload.profile import example_profile
    from superpod_sim.workload.trace import RequestSLO, RequestTrace, SyntheticTrace

    model = example_profile()
    first = RequestTrace(
        request_id="a", session_id="s", arrival_ns=0, model_version=model.model_version,
        prefix_signature="opaque", branch_id="root", input_tokens=32, output_tokens=2,
        prefill_instance="local", decode_instance="local", slo=RequestSLO(1_000_000, 100_000),
    )
    future = replace(first, request_id="future_a", arrival_ns=500_000)

    def observed(a, b):
        sim = SimKernel(seed=43)
        captures = []

        class Policy:
            def select_prefix(self, request, ready_bundles, routes, views):
                assert type(request) is ArrivedRequest
                assert type(views) is L3Full
                assert tuple(f.name for f in fields(request)) == (
                    "request_id", "arrival_ns", "input_tokens"
                )
                captures.append((request, ready_bundles, routes, views))
                return RestorePlan()

        runtime = ServingRuntime(
            sim, build_topology("lab-4"), model, {"local": Instance(("npu0",))},
            prefix_probe=Policy(), probe_tier="L3_full",
        )
        runtime.submit(SyntheticTrace((a, b), seed=43))
        sim.run(2_000)
        assert len(captures) == 1
        assert captures[0][0] == ArrivedRequest("a", 0, 32)
        return captures

    assert observed(first, future) == observed(
        replace(first, output_tokens=101),
        replace(future, request_id="future_b", arrival_ns=900_000,
                input_tokens=1_024, output_tokens=333),
    )
