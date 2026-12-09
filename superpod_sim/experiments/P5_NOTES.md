# P5 experiment and calibration evidence

## Acceptance boundary

This stage starts from T3 `57d695d` and changes only `superpod_sim/experiments/`.
The report requests exact B4-02/03/04 text from `03_T3验收.md`. The
report command accepts the owner's original; if it is unavailable, it labels
the T3 repository excerpts as provisional, not owner-verbatim. The available
Library execution prompt contains five gates; the supplied P5 request
references a separate seven-gate v2. Unseen clauses are not marked passed.

These results describe direction and sensitivity in a synthetic
Full+Linear controlled experiment, not live model execution, not calibrated
device performance, and not T4 signoff. P6 is outside this change.

## Reproduce

From the repository root after installing `./superpod_sim[test]`:

```sh
python -m superpod_sim.experiments.matrix --output /tmp/p5-pairs --phase pilot --max-wall-seconds 600
python -m superpod_sim.experiments.matrix --output /tmp/p5-pairs --phase full --max-wall-seconds 600
python -m superpod_sim.experiments.audit_matrix /tmp/p5-pairs
python -m superpod_sim.experiments.effects /tmp/p5-pairs/matrix.json --output /tmp/p5-effects.json
python -m superpod_sim.experiments.holdout --output /tmp/p5-holdout
python -m superpod_sim.experiments.structure --output /tmp/p5-1024-structure.json
python -m superpod_sim.experiments.calibrate --profile lab-4 > /tmp/p5-calibration.json
python -m superpod_sim.experiments.report lab4 --output /tmp/p5-report \
  --matrix /tmp/p5-pairs/matrix.json --effects /tmp/p5-effects.json \
  --holdout /tmp/p5-holdout/holdout.json --calibration /tmp/p5-calibration.json
python -m superpod_sim.experiments.report verify /tmp/p5-report
python -m pytest -q -W error
```

Supply the exact decision file with `--decision-03 PATH` to generate the
owner-text-labeled report. For a stable comparison, do not use host
wall times as input to the simulator or compare the wall diagnostic as
canonical output. The 600-second argument is a local operational ceiling for
this evidence run, not a user-specified wall budget or an estimate of token use.

## Method and deviations

- 64-rank closed-loop controlled replay, not integrated policies in P3
  ServingRuntime. Each cell uses deterministic, materially seed-varied
  arrivals and contexts; every treatment for a seed sees the same input and
  rank layout. Both families are **synthetic model proxies**. The strong
  control is a longest legal joint-prefix proxy, not a claim of running
  FlashStates. Extra-capacity control is unpaired.
- Pilot uses two seeds first. Setup/graph, event processing, metrics plus
  validation, and serialization are measured for each cell; conservative
  budget includes the pilot and wrapper overhead. Cut scan groups to three
  before cutting seed count to four, and do not compute effects if a block is
  incomplete. Report exploratory paired seed intervals; missing metrics stay
  missing. No threshold is treated as a simulator acceptance KPI.
- Holdout compares synthetic Full+Linear decision arms at varied simulated
  service capacities with reserved fitting identities kept disjoint. A
  hardware-observed service holdout is unavailable, so device residuals and
  confidence limits remain unknown. HIXL batch-throughput seeds, exact measured
  input schema and fallback operator proxy are distinct. `calibrated` refuses
  missing required data. No use of batch throughput as single-copy latency or
  cross-cabinet P99.
- P/D policy injection, live EP fan-in, uncalibrated remote DDR and 1024-card
  numerical/serving performance are not inferable from these runs. The 1024
  ModelArts and product topology checks are performed separately and
  **structural only**. Preserve the two T2 grant kickoff conditions:
  measured 950 profiles/traces, and explicit backend/registration permissions.
- Slow-request evidence ties request/copy ownership and actual queue events to
  sources; shared overlapping traffic alone is not attributed as causality.
  Stage P99 values are never summed.
