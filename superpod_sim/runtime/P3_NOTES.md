# P3 acceptance: workload, runtime and TruthState

P3 builds on T2 `1fa249b`. It implements **CPU-only event and byte replay**.
It does not run neural network numerical kernels, reproduce HCCL routing, or
measure Ascend 950 hardware. P4 remains outside this change.

## Reproduce

From the repository root, Python 3.11 or newer:

```sh
python -m pip install './superpod_sim[test]'
python -m pytest -q -W error
python -m superpod_sim.runtime.serving --seed 43 --output /tmp/p3-lab-smoke
```

The smoke emits `events.jsonl`, `config.json`, `requests.json`,
`summary.json`, and `metrics.json`. Durations and byte counts are simulated.
Do not use these results for a hardware or numerical-accuracy claim. The
smoke deliberately exercises both local decode and Prefill→Decode handover.
The existing CI command discovers the P3 tests, including the entry point's
cross-process event hash check. T2 baselines, freeze files, and CI workflow
are unchanged.

## Review inputs and precedence

1. Design §3 (RequestTrace, ModelProfile, ServingRuntime, TruthState).
2. T1 B0-01–09 and C1–C3 as preserved in the signed repository disposition
   register. The separately named `01_T1决策_偏差确认.md` was not available in
   the delivery workspace; the signed register includes both sets of rulings.
3. `frozen/views.py`, `frozen/engine_api.py` and the final v1.0 signature
   table. These supersede the historical v0.9 five-state/Fence draft.
4. [T2_NOTES.md](../T2_NOTES.md), including its six limits and C2 disposition.
5. The P3 execution prompt and latest user scope.

## P3/P4 boundary

- C1: [five payload shapes for review](C1_PAYLOAD_DRAFT.md). The nominal frozen
  action types have not changed; this stage does not apply proposals.
- C2: Copy is driven by the existing `CopyAsync` and terminal callbacks.
  The copy layer accounts partial wire bytes and determines same-tick
  successful completion. Ownership is distinct: the target cannot decode
  until all required copies have completed and an ACK has committed the exact
  handover. Abort leaves original ownership in place and invalidates the
  unfinished destination, without undoing transmitted bytes.
- C3: the trusted issuer emits the exact declared tier, not a richer subclass
  viewed through a base annotation. P4 static checking is still needed.

## Deviations and review items (5)

| ID | Boundary | What it changes |
|---|---|---|
| B3-01 | The accessible frozen views prose does not have a separate parameter-by-tier table. | B0-09 is enforced with exact frozen types and least-privilege argument projections. No routes/deadlines at L0/L1 and no ready bundles below L3. P4 must sign off any lower-tier local-only baseline subset; no silent widening. |
| B3-02 | Existing P2 fabric tokens are descriptive strings, not strongly opaque bytes. | P3 passes only the scoped fabric-issued token at the authorized tier, never a path or resource graph. Plugins must not parse token text. Stronger opacity or a route-to-telemetry schema change needs its own P2/P4 review. |
| B3-03 | P3 expects real traces to be pre-anonymized, and the delivered run uses synthetic service profile and trace. | Schema validation cannot prove de-identification; no real-trace exposure, numerical accuracy, 950 benchmark, or strategy KPI is claimed. |
| B3-04 | P/D reshaping moves byte-compatible head intervals and charges pack/transfer/unpack. | Unsupported packing or dtype conversions are not emulated. Physical range attribution is a byte model, not tensor-content validation. |
| B3-05 | C2 is implemented at the handover/copy coordinator. Default serving replays do not inject external user cancellation. | C2 failure/cancellation/ACK timing is verified by focused tests, not inferred from the successful serving smoke. This avoids conflating a completed copy with target ownership. |

## Reference smoke (seed 43)

Six requests from three synthetic sessions: one colocated and five handed over.
The disaggregated scenario exercises TP2→TP1; a focused test also exercises a PP
change. The trace reports TTFT P50/P99 **5.331/7.604 ms** and TPOT P50/P99
**37.335/47.022 µs** for this particular simulation only. First-token timing is
modeled through the first decode completion, not a separate Prefill-logits path.
The default scenario is deliberately small to make its dependency and byte
ledger auditable, not a distributional experiment.

Independent runs with Python hash seeds 1 and 171 emitted the same event
SHA-256: `beafe89b89fd8486f3885ece64633d9c644a7ade6d83dc1f521047cbdca1f035`.
The runtime comparison also checks recorded token times, the TTFT/TPOT
arithmetic, and that every disaggregated request decodes only after its
ownership commit. A separate test varies the unseen future trace and
recorded output count without changing the first policy invocation.
