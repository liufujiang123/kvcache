# Superpod simulator: P0 contracts

This directory is the scaffold for a request/flow-level discrete-event
simulator. It contains typed interfaces, a synthetic 4-NPU profile, and
hand-derived expected results. It cannot run a simulation yet. No physical
bandwidth, latency, or optimization gain has been measured here.

From the repository root, with Python 3.11 or newer:

```sh
python -m pip install -e './superpod_sim[test]'
python -m pytest -q superpod_sim/tests
```

- `frozen/views.py`: exact policy tier projection (L0–L3), immutable
  observations tagged with a window and generation, no future trace fields.
- `frozen/engine_api.py`: abstract API and event keys, not an engine.
- `params/lab4.yaml`: synthetic dual-NUMA, 4-NPU, dual-UB-plane profile.
  Hardware peak references are isolated from the assumed service parameters.
- `tests/golden/`: hand-derived cases in integer nanoseconds and decimal
  bytes/second. Tests validate the fixtures without solving flow contention.

## 偏差清单 / T1 decisions pending

- **B0-01 — Weighted max-min wording.** A weighted throughput sum objective
  can starve flows. For P1, propose lexicographic maximization of the
  nondecreasing normalized rate vector `x_f / w_f` subject to `A x <= C`,
  using weighted progressive filling. Resource fairness and golden expectations
  depend on this distinction. Confirm this, not a weighted-sum LP.
- **B0-02 — Allocation and DMA.** Capacity-only allocation reserves bytes, not
  DMA descriptors. A separately launched copy must earn a descriptor and obey
  its own dependencies. This resolves the draft's contradictory allocation
  wording and avoids tying up an unused transfer slot. Confirm for P1.
- **B0-03 — Same-tick order.** Treat completion/release as one phase before
  admission, decision, and launch. New events must not rewind to an earlier
  phase of the current tick. For zero-duration operations, explicitly settle
  eligible no-op work in-place or advance a resource-consuming operation by
  one tick; do not silently run a past phase. Confirm before queue implementation.
- **B0-04 — Real vs virtual CPU cost.** Seeded replays must charge virtual
  CPU time from a fixed cost model/profile. Real wall-clock measurements are
  diagnostic and kept outside canonical event records; the 10x scalability
  target is a separate wall-clock benchmark, not a P0 result. Confirm separation.
- **B0-05 — Fence observability.** `Fence(h) -> int` refers to the observed
  completion tick. A future tick is not stable as contention evolves. Confirm
  the pre-completion convention (e.g. register a dependency/callback, or query
  a pending/completed status); the draft method shape is retained in P0.
- **B0-06 — State vs pinning.** A ready object may be pinned while a copy is
  in-flight. Model pins/leases separately from durable object lifecycle, with
  generation-safe release. Confirm for P3; no TruthState is implemented here.
- **B0-07 — Signature concretization.** The draft enumerates semantic fields,
  not machine-readable Python signatures for every record. P0 assigns typed
  observation shapes and units, names concrete primitive types, and leaves
  unspecified policy payloads opaque. Confirm these projections and the
  allocation handle return before future implementations depend on them.
- **B0-08 — Transfer routing and modes.** The resource-level `Copy` needs
  `path` and `mode`, but the frozen five-field `CopyAsync` plan does not carry
  them. Keep that draft shape in P0. Before pluggable placement, approve an
  engine-validated route token and access mode at the unique copy entry point;
  do not guess them or add a second transfer path that bypasses validation.
- **B0-09 — Policy argument visibility.** Tier authorization must also apply
  to arguments outside `views`, including route candidates, ready bundles,
  request data, and deadlines. They must be read-only, authorized projections
  with no extra global metadata or future events. Keep the opaque P0 types;
  confirm per-tier projections before passing concrete objects to policies.
