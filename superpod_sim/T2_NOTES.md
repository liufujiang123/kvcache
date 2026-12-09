# T2 verification and handoffs

## What this checkpoint verifies

- P1's discrete-event engine implements signed same-tick priority, the single token-checked copy entry point, completion notification, byte-only allocation, staged sequencing, and exact lexicographic weighted max-min service. Tests cover CPU slots, NUMA/DDR, HBM contention, plane isolation/merging, outage and recovery, readiness, pinning and memory limits, and monotonic generations.
- The three hand-derived fixtures still finish at 10/10 ms (duplex), 10/15 ms (independent paths) and 15/20 ms (shared egress). Per-resource wire accounting is independently checked against the event records. Three seeds run twice on each of two contention graphs; the integration replay also compares raw JSONL over P2-generated graphs.
- P2 generates and validates six hardware profiles, with distinct ModelArts 1024 and product-equivalent 1024 graphs. Its 24 HIXL batch throughput curves contain 192 measurements independently matched to the [pinned upstream tables](https://gitcode.com/cann/hixl/blob/cd4c5e86f5ca5a654226b0a677eb07915540e03c/benchmarks/performance_en.md). Their effective rates are not substituted for a vendor peak or a path outside their scope.
- For commands and the 10× interpretation, see [README.md](README.md). The speed gate is a wall-clock diagnostic for eight contending copies; trace capture is enabled. It is separate from deterministic simulated policy CPU accounting.

## Reference CPU run

111 tests passed, including 31 P1 and 25 P2 focused cases. The table reports the
median of 15 repeats per row on a cloud CPU reference run. All six rows produced
byte-identical event records across repeats; the 16 MiB rows were also identical
under two independent Python hash seeds.

| Profile | MiB / copy | Simulated time (ms) | Traced wall (ms) | Sim / wall | With graph setup |
|---|---:|---:|---:|---:|---:|
| lab-4 | 16 | 0.367 | 2.001 | 0.18× | 0.01× |
| lab-4 | 64 | 1.373 | 1.795 | 0.77× | 0.05× |
| lab-4 | 1024 | 21.506 | 1.781 | 12.08× | 0.78× |
| atlas950-64 | 16 | 0.387 | 2.638 | 0.15× | 0.01× |
| atlas950-64 | 64 | 1.393 | 2.587 | 0.54× | 0.04× |
| atlas950-64 | 1024 | 21.526 | 2.335 | 9.22× | 0.58× |

## Deviations and limits (6)

| ID | Limit | Consequence |
|---|---|---|
| B1-01 | No real serving runtime, persistent TruthState, or policy sandbox in P1. P1 checks published-copy readiness and guards identity generations; the store, legal mixed prefixes, P/D handoff, authorized policy argument issue and C1/C3 remain with the later stages. | Do not use the kernel alone to assert end-to-end state correctness. |
| B1-02 | Compute work is a service-time proxy with configured stream/slot constraints and independently modeled memory traffic, not cycle scheduling of Cube/Vector units. EP/TP schedules are deterministic equivalents, not HCCL firmware. No approximate small-flow aggregation; coalescing same-phase progressive-filling solves has zero tick and byte error in tested cases. | Results are useful for contention hypotheses, not operator-latency or 1024-active-rank performance claims. |
| B2-01 | Per-rank internal fabric in the larger systems is an equivalent graph. ModelArts 1024 cabinet uplinks follow the published Table 2 port relationship; product uses its own equivalent cuts, not a borrowed ModelArts port map. | Confirm rack-specific routes and cuts before drawing hardware-placement conclusions. |
| B2-02 | Effective hardware rates and individual copy latency are not fully measured. Six packaged profiles are explore-mode; calibration mode refuses assumed required rates. Public HIXL data are batch throughput with protocol, direction and channel count intact. | No calibrated 950 TTFT/TPOT or cross-cabinet latency claim. |
| B2-03 | Device-initiated/mapped-remote backends need explicit authorization; arbitrary implicit remote pointers, remote DDR, and coherence are not assumed. Default staged transfers use a bounded pinned DDR subset, local to both participating devices. | Obtain actual backend, endpoint/registration, and memory authorization before enabling a real path. |
| B2-04 | Multi-superpod and GPU reference profiles use illustrative fabric assumptions. | These are structural/sensitivity scenarios, not performance baselines. |

## T1 handoff C2: explicitly specified in P1

An active cancellation applies only for a trigger declared in `CopyPlan.cancel_on`.
An accepted request takes effect at the next legal COMPLETE/RELEASE phase.
Successful completion at that same simulation tick wins. Otherwise already
transferred bytes remain charged, a remaining leg cannot start, and descriptors,
pinned buffers and temporary staging space are released only when the simulated
abort takes effect. CPU work already handed off is non-preemptive and charged
through its own completion. Cancellation never fires the success callback or
permits publication. The success-only `FenceState` union is unchanged; terminal
status is available separately to trusted engine code. These semantics describe
the simulator, not hardware support for cancellation of HIXL/UB transactions.

## Next gate

T2 is the stopping point for this change. P3 workload/serving runtime and P4
policies need a separate start; no strategy speedup or funding KPI is inferred
from these tests.
