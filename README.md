# kv950: hybrid inference-state policy prototype

CPU-only, standard-library research prototype. It models byte-budgeted allocation, explicitly enabled directional transfer paths, and whole-prefix KV + recurrent-checkpoint reuse. It neither opens device memory nor benchmarks Ascend 950. Example link costs and traces are synthetic.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m kv950.demo
python3 -B -m kv950.replay
```

- `allocator.py`: bounded LCM page planning, extent fallback, cross-type empty-page reuse, in-flight pins.
- `topology.py`: specified copy paths, exposed prefetch cost and exact-recompute fallback.
- `reuse.py`: model/layout/token compatibility, atomic manifest publication, pinning and physical reclaim accounting.
- `policy.py`: isolated, topology-cost-aware admission/eviction scoring primitives.

The counterexample replay shows why an occupied mixed-type page may strand otherwise free bytes, and why the longest valid prefix need not be the cheapest after route queueing. It is a deterministic sensitivity check, not a throughput/latency benchmark.

The reference modules are not a concurrent distributed allocator. The producer must attest real tensors and coverage before publishing. Model-data copying, correctness on device, COW, remote registration, P/D handoff, and hardware measurements are not implemented. Platform integration should opt into explicit measured routes; remote dereferencing is not assumed.
