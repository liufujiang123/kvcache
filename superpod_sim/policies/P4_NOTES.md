# P4: plugins, baselines, contracts and controlled replay

## Inputs and approval boundary

Reviewed design §4, §5 baselines and §6; the signed repository T1 register
(B0-01–09 and C1–C3); the two runtime-facing frozen contracts; the P3 C1 draft;
and the research methods in proposal §1.4. The latest P4 message authorizes
A1–A3. The owner has now supplied the full 02 decision and confirmed its
T2/P3 acceptances and C1 approval with actions. The P4 prompt's inverted C3
sentence is superseded by the owner's explicit correction: policy may read
its declared tier and all inherited lower tiers; any higher-tier read,
including by a cast or an auxiliary argument, is rejected. No frozen file
is changed and no tier re-signoff is needed.

## Run

```sh
python -m pip install './superpod_sim[test]'
python -m superpod_sim.policies.staticcheck
python -m pytest -q -W error
python -m superpod_sim.policies.replay --output /tmp/p4-matrix
python -m superpod_sim.metrics.rows --fund-mapping
```

The command double-runs each of the four baselines and requires equal
canonical results, then writes all eight paired-factor cells (one seed).
Outputs include `matrix.json`, actual P1 events/configuration/resource
evidence and per-cell metrics. The default matrix uses the atlas950-64 topology and all 64 modeled ranks,
with a fixed trace and one common event engine per cell. A small `--active-devices
4` case remains available for developer tests. Actual active ranks and overlap
are checked from wire and operator ledgers, not topology cardinality.
P2 inputs are in explore mode and no 950 calibration was performed. Wall-clock timings are separate from canonical
events: each replay records graph/workload setup, event processing, metrics
and serialization. **P5 budget must include setup**, not just the simulation
loop. The T2 atlas64 9.22× recorded reference does not gate P1 per the signed
decision.

Allocation compares fixed bands vs elastic on the same 8192 B local budget;
the standalone scale-up baseline is separately labelled and exposes a larger
capacity, so it is not a paired point. The four baselines are fixed type
bands, local dynamic arena, authorized remote arena with LRU, and fixed bands
with larger capacity. The P4 allocator unit tests also exercise cross-domain
loan bounds, pinned/in-flight exclusions and fenced compaction. No metadata
loan is counted as a physical copy. Fragmentation snapshots are taken at each
presented demand before allocation, then aggregated with their byte
denominators; individual scopes and samples remain in the result.

The placement factor uses the same registered asynchronous CopyAsync
backend, candidate replica locations, history payload and independently
injected competing transfer. The blind route is a deterministic configured
default, not credited as a policy decision. Prefetch remains off in this
matrix and has separate eligibility and deadline tests. The reuse factor
compares local Full-KV plus recurrent replay with grouped Full+Linear
recovery. Admission and true-byte dependency-closure eviction have independent
tests; they are not benchmarked as improvements on preseeded warm manifests.

## A1 and A2: explicit argument boundaries

- `LocalReadyEntry` provides only ID and compatible Full-KV prefix length at
  L1+; trusted eligibility requires current generation and matches on prefix,
  model/layout, tenant/share domain, locality domain and instance. It does
  not attest usable recurrent state. The L3 global-ready list is issued only
  to the L3 reuse role and only for the authorized request scope.
- `RouteInfo` is a read-only L2+ projection of a real topology-issued token,
  the route's modeled plane(s), source injection direction `out` (local when
  absent), and conservative current residual payload rate in B/s. No token
  text is parsed. Residual capacity is not a future fence, and the scalar
  summary is not a multi-leg latency guarantee. When unavailable, the route
  is not supplied. The issuer preserves authorized candidate order.
- Static checks include declared-tier views/arguments, engine internals and
  route-token string extraction/order. This is a static policy check, **not**
  a sandbox for arbitrary Python. No P1/P2/P3 or frozen source files changed.

## A3 / C1 disposition: five review decisions

| ID | Decision | Consequence |
|---|---|---|
| C1-01 | All-or-none proposal preflight, then all-or-none publication of batch results. | No submission on a known-invalid member. Asynchronous work already accepted remains physically charged if another copy fails; no speculative state is published. |
| C1-02 | Duplicate transfer state or conflicting actions are rejected, not silently deduplicated or resolved by order. | Validate the entire tuple and its scoped state–route pair relation before applying an action. Reclaim previews exclude held/in-flight bytes. |
| C1-03 | Issuance binds the proposed action to one decision tick, scope and generation; it is single-use. | Revalidate current state/path/capacity before submit; no policy-controlled generation, route string parsing or delayed application of expired proposals. |
| C1-04 | Explicit receipt codes: accepted, wait, bad payload, conflict, out of scope, stale, temporarily unavailable. | Wait/stale/unavailable may be reconsidered only after a relevant state event and fresh scope; validation/authorization failures do not auto-retry. |
| C1-05 | All invocation arrivals pay positive fixed virtual CPU, including denied proposals and plugin exceptions. | Replay uses P1 CPU accounting, not wall-clock time. Trusted ordering is not credited to the policy. |

The five payload implementations extend the already signed nominal T1 types
without changing any file under `frozen/`. The C1 gate checks exact structure;
a preflight receipt is neither a mutation nor a copy fence.

## Deviations and remaining work (3)

| ID | Boundary |
|---|---|
| B4-02 | P4 trusted issuing/acting lives in the standalone P4 controlled replay, not in the unmodified P3 ServingRuntime. The unchanged P3 path is smoked separately; the P4 end-to-end path exercises policy, actual P1 transfers, publication before decode, and metrics. It is not P4 policy injection into the full P3 workload. |
| B4-03 | Preseeded Full+Linear matrix. Coordinator/selector/alternative-pressure and prefetch cases are tested separately; matrix does not quantify these additional mechanisms or sparse-policy gains. |
| B4-04 | Profile and workloads are synthetic; 10% hit-rate and 15% latency are project hypotheses for calibrated controlled evaluation, not simulator promises. No numerical-precision or 950 hardware claim. |

The older GitHub Actions workflow is confirmed successful for
[T2](https://github.com/liufujiang123/kvcache/actions/runs/48340568219),
[P3](https://github.com/liufujiang123/kvcache/actions/runs/48342716852) and the
[initial P4 review](https://github.com/liufujiang123/kvcache/actions/runs/48354270613).
Do not infer that a newer commit has passed hosted CI from these records.

Keep the following grant kickoff negotiation items open: (1) real 950
profile/trace access and target-window measurements before calibrated mode;
(2) explicit backend, endpoint-registration and hardware/driver authority
for device-initiated/mapped-remote accesses. We have not requested those
externally.

Stop at the T3 review checkpoint; do not start P5 here.
