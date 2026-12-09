"""P3 open-loop serving driver. This is an event/byte model, not model execution."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from ..fabric.bandwidth import PROFILE_FILES
from ..frozen.engine_api import CopyMode, CopyPlan, Phase
from ..simkernel.collective import all_reduce_rounds, all_to_all_rounds, submit
from ..simkernel.invariants import assert_byte_conservation
from ..simkernel.kernel import SimKernel
from ..topology.generator import build_topology
from ..truthstate.store import StateKey, TruthState
from ..workload.profile import LayerKind, ModelProfile, example_profile
from ..workload.trace import RealTrace, RequestTrace, SyntheticTrace
from .pd_handover import PDHandover, ShardTransfer


@dataclass(frozen=True, slots=True)
class Instance:
    """Physical accelerator grid; ranks are ordered by PP stage, then TP rank.

    EP groups partition the TP grid for equivalent all-to-all only. Attention
    states live on that grid, not repeated across an independent EP mesh.
    """

    devices: tuple[str, ...]
    tp: int = 1
    pp: int = 1
    ep: int = 1

    def __post_init__(self):
        if (type(self.devices) is not tuple or not self.devices
                or any(type(i) is not int or i < 1 for i in (self.tp, self.pp, self.ep))
                or len(set(self.devices)) != len(self.devices)
                or len(self.devices) != self.tp * self.pp or self.tp % self.ep):
            raise ValueError("instance needs distinct devices on a PP×TP grid, with EP dividing TP")

    def ranks(self, stage):
        return self.devices[stage * self.tp:(stage + 1) * self.tp]


@dataclass(frozen=True, slots=True)
class ServingConfig:
    chunk_tokens: int = 128
    max_batch: int = 4
    batch_wait_ns: int = 10_000
    activation_bytes_per_token: int = 512

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.chunk_tokens, self.max_batch,
                                             self.batch_wait_ns, self.activation_bytes_per_token))
                or min(self.chunk_tokens, self.max_batch, self.activation_bytes_per_token) < 1
                or self.batch_wait_ns < 0):
            raise ValueError("invalid batch or communication geometry")


@dataclass(frozen=True, slots=True)
class _Object:
    key: StateKey
    allocation: str
    nbytes: int


@dataclass(slots=True)
class _Request:
    row: RequestTrace
    context: int = 0
    tokens_ns: list[int] = field(default_factory=list)
    objects: dict[tuple[str, str, int, int], _Object] = field(default_factory=dict)
    ticket: object = None
    state: str = "not_arrived"
    reason: str | None = None
    finish_ns: int | None = None
    selected: dict = field(default_factory=dict)
    bytes: dict[str, int] = field(default_factory=dict)

    def charge(self, key, value):
        if value:
            self.bytes[key] = self.bytes.get(key, 0) + value


class ServingRuntime:
    """CPU-batched replay + state lifetime + actual P1 transfer dependencies.

    The latency proxy emits token 0 at the first decode completion, even for
    colocated requests. It intentionally does not sample on the prefill rank.

    Numerical payloads are not materialized. P3's reference path does not
    perform cross-request cache hits. The optional probe sees the frozen
    projection only; its result has no side effects until P4.
    """

    def __init__(self, sim, topology, profile: ModelProfile, instances: dict[str, Instance],
                 *, config=ServingConfig(), prefix_probe=None, probe_tier="L0_bare"):
        self.sim, self.topology, self.profile = sim, topology, profile
        self.instances, self.config = dict(instances), config
        self.store = TruthState()
        self.pd = PDHandover(sim, self.store)
        self.prefix_probe = prefix_probe
        if prefix_probe is not None:
            from .authorization import PolicyArgumentIssuer
            self.issuer = PolicyArgumentIssuer(sim, probe_tier)
        self._workers, self._streams, self._routes = {}, {}, {}
        self._queues, self._timers, self._busy = {}, set(), set()
        self._requests = []
        self._trace_type = None
        self._extras = []
        devices_seen = set()
        self._stages = {}
        for name, instance in self.instances.items():
            if not name or any(x in devices_seen for x in instance.devices):
                raise ValueError("instance device sets must be disjoint")
            if instance.pp > len(profile.layers):
                raise ValueError("PP stages cannot split a profile layer group")
            for i, layer in enumerate(profile.layers):
                self._stages[name, layer.layer_id] = i * instance.pp // len(profile.layers)
            for rank, device in enumerate(instance.devices):
                devices_seen.add(device)
                endpoint = topology.endpoints[device]
                if endpoint.kind not in ("npu", "gpu"):
                    raise ValueError("serving requires accelerator endpoints")
                self._workers[device] = topology.install_compute(sim, endpoint.numa)
                self._streams[device] = topology.install_compute(sim, device)["stream"]
                pool = sim.resources.memory[device]
                # Topology already excludes a default reserve for the same roles.
                # Apply the larger exclusion instead of subtracting weights twice.
                budget = profile.state_budget(pool.capacity, tp_size=instance.tp,
                                              tp_rank=rank % instance.tp, pp_stage=rank // instance.tp)
                model_reserve = pool.capacity - budget
                if model_reserve > pool.reserved:
                    self._extras.append(sim.Alloc(device, model_reserve - pool.reserved, 1))

    def submit(self, trace: SyntheticTrace | RealTrace):
        if self._trace_type is not None:
            raise ValueError("one immutable trace per runtime; do not mix datasets")
        if type(trace) not in (SyntheticTrace, RealTrace):
            raise TypeError("serving requires a typed open-loop trace")
        for row in trace.requests:
            if (row.prefill_instance not in self.instances or row.decode_instance not in self.instances
                    or row.model_version != self.profile.model_version
                    or row.arrival_ns < self.sim.now_ns):
                raise ValueError("trace contains an unknown instance/model or an elapsed arrival")
        self._trace_type = type(trace).__name__
        for row in trace.requests:
            job = _Request(row)
            self._requests.append(job)
            self.sim.schedule(row.arrival_ns, Phase.ADMISSION, lambda job=job: self._arrived(job))

    def _cost(self, name):
        return self.topology.profile.latency(name)

    def _cpu(self, instance, role, cost, kind, callback, request=None):
        endpoint = self.instances[instance].devices[0]
        self.sim.cpu_task(self._workers[endpoint][role], cost, kind=kind,
                          request=request, on_complete=callback)

    def _emit(self, job, event, **payload):
        self.sim.record.emit(self.sim.now_ns, event, request=job.row.request_id, **payload)

    def _arrived(self, job):
        job.state = "admission"
        self._emit(job, "request_arrival", input_tokens=job.row.input_tokens,
                   session=job.row.session_id, branch=job.row.branch_id)
        if self.prefix_probe is None:
            self._enqueue(job, "prefill")
        else:
            endpoint = self.instances[job.row.prefill_instance].devices[0]
            request = job.row.arrived(self.sim.now_ns)
            self.sim.call_policy(self._workers[endpoint]["scheduler"],
                                 lambda: self.issuer.select_prefix(self.prefix_probe, request, view_scopes={
                                     "pools": self.instances[job.row.prefill_instance].devices,
                                     "slots": (self._workers[endpoint]["scheduler"],),
                                 }),
                                 request=job.row.request_id,
                                 on_complete=lambda *_: self._enqueue(job, "prefill"))

    def _enqueue(self, job, phase):
        job.state = phase + "_queued"
        instance = getattr(job.row, phase + "_instance")
        queue = self._queues.setdefault(instance, [])
        queue.append((phase, job))
        self._arm(instance)

    def _arm(self, instance):
        if not self._queues[instance] or instance in self._busy or instance in self._timers:
            return
        self._timers.add(instance)
        tick = self.sim.now_ns + self.config.batch_wait_ns
        if tick == self.sim.now_ns:
            self.sim.soon(Phase.DECISION, lambda: self._batch(instance))
        else:
            self.sim.schedule(tick, Phase.DECISION, lambda: self._batch(instance))

    def _batch(self, instance):
        self._timers.remove(instance)
        queue = self._queues[instance]
        phase = queue[0][0]
        batch, rest = [], []
        for candidate, job in queue:
            if candidate == phase and len(batch) < self.config.max_batch:
                job.state = phase + "_running"
                batch.append(job)
            else:
                rest.append((candidate, job))
        self._queues[instance] = rest
        self._busy.add(instance)
        self.sim.record.emit(self.sim.now_ns, "serving_batch", instance=instance, stage=phase,
                             requests=[job.row.request_id for job in batch])
        setup = self._cost("cpu_batch_setup_ns")
        if phase == "prefill":
            cost = self.topology.profile.parameters["cpu_tokenize_ns_per_token"].service(
                "ns/token", calibrated=self.topology.profile.calibrated, allow_zero=True)
            setup += cost * sum(
                job.row.input_tokens for job in batch if not job.context
            )
        self._cpu(instance, "scheduler", setup, "serving_batch_setup",
                  lambda _: self._cpu(instance, "submit", self._cost("cpu_launch_ns"),
                                      "serving_batch_submit",
                                      lambda _: self._work_batch(instance, phase, batch)))

    def _work_batch(self, instance, phase, batch):
        pending = len(batch)
        def finished():
            nonlocal pending
            pending -= 1
            if not pending:
                self._busy.remove(instance)
                self._arm(instance)

        for job in batch:
            if phase == "decode":
                if job.ticket is not None and not job.tokens_ns:
                    self.pd.assert_decode_ready(job.ticket)
                self.store.assert_ready(tuple(obj.key for obj in job.objects.values()),
                                        owner=instance)
                self._emit(job, "decode_start", index=len(job.tokens_ns))
            tokens = (1 if phase == "decode" else
                      min(self.config.chunk_tokens, job.row.input_tokens - job.context))
            if phase == "prefill":
                checkpoint_distances = [layer.checkpoint_interval_tokens
                                        - job.context % layer.checkpoint_interval_tokens
                                        for layer in self.profile.layers
                                        if layer.checkpoint_interval_tokens]
                tokens = min([tokens, *checkpoint_distances])
            assert tokens > 0
            self._group(job, instance, phase, tokens, 0, finished)

    def _group(self, job, instance_name, phase, tokens, layer_index, batch_done):
        if layer_index == len(self.profile.layers):
            self._cpu(instance_name, "completion", self._cost("cpu_completion_ns"),
                      "serving_batch_completion",
                      lambda _: self._step_done(job, instance_name, phase, tokens, batch_done),
                      request=job.row.request_id)
            return
        layer = self.profile.layers[layer_index]
        instance = self.instances[instance_name]
        stage = self._stages[instance_name, layer.layer_id]
        ranks = instance.ranks(stage)
        pending = len(ranks)
        def next_group():
            self._group(job, instance_name, phase, tokens, layer_index + 1, batch_done)

        def communicate():
            if layer_index + 1 == len(self.profile.layers):
                next_group()
            else:
                next_layer = self.profile.layers[layer_index + 1]
                new_stage = self._stages[instance_name, next_layer.layer_id]
                if new_stage != stage:
                    payload = tokens * self.config.activation_bytes_per_token
                    quotient, extra = divmod(payload, instance.tp)
                    edges = tuple((src, dst, quotient + int(i < extra)) for i, (src, dst)
                                  in enumerate(zip(ranks, instance.ranks(new_stage))) if quotient + int(i < extra))
                    self._pipeline(job, edges, next_group,
                                   lambda reason: self._fail_step(job, batch_done, reason))
                else:
                    next_group()

        def rank_done():
            nonlocal pending
            pending -= 1
            if not pending:
                self._collectives(job, ranks, instance.ep, tokens, layer.layer_id, communicate,
                                  lambda reason: self._fail_step(job, batch_done, reason))

        # Build all per-rank allocations up front. No rank computed if another
        # rank cannot reserve; the memory failure path can retire safely.
        try:
            plans = [self._prepare(job, instance_name, layer, i, device, tokens)
                     for i, device in enumerate(ranks)]
        except MemoryError:
            self._fail_step(job, batch_done, "state_capacity")
            return
        for rank, (device, plan) in enumerate(zip(ranks, plans)):
            self._execute(job, instance_name, layer, device, rank, tokens, plan, rank_done)

    def _route(self, src, dst):
        key = src, dst
        if key not in self._routes:
            mode = CopyMode.LOCAL if src == dst else CopyMode.REGISTERED_ASYNC
            route = self.topology.install_route(self.sim, src, dst, mode, registered=src != dst)
            self._routes[key] = (route.token, mode)
        return self._routes[key]

    def _pipeline(self, job, edges, done, fail):
        if not edges:
            done()
            return
        pending = len(edges)
        failure = None
        def settled(status, _):
            nonlocal pending, failure
            if status != "completed":
                failure = status
            pending -= 1
            if not pending:
                fail(failure) if failure else done()
        try:
            plans = tuple(CopyPlan(src, dst, size, 0, (), *self._route(src, dst))
                          for src, dst, size in edges)
        except (ValueError, KeyError):
            fail("pipeline_route")
            return
        for plan in plans:
            src, dst, size = plan.src, plan.dst, plan.bytes
            try:
                h = self.sim.CopyAsync(plan)
            except (ValueError, KeyError, MemoryError):
                settled("pipeline_copy_rejected", self.sim.now_ns)
                continue
            job.charge("pipeline_bytes", size)
            self._emit(job, "pipeline_copy", handle=h, bytes=size, src=src, dst=dst)
            self.sim.when_copy_terminal(h, settled)

    def _collectives(self, job, ranks, ep, tokens, layer_id, done, fail):
        payload = max(len(ranks), tokens * self.config.activation_bytes_per_token)
        items = []
        if len(ranks) > 1:
            items.append(("tp", all_reduce_rounds(ranks, payload)))
        if ep > 1:
            for start in range(0, len(ranks), ep):
                items.append((f"ep:{start}", all_to_all_rounds(ranks[start:start + ep],
                                                              max(1, payload // ep))))
        def launch(i):
            if i == len(items):
                done()
                return
            kind, rounds = items[i]
            size = sum(edge.bytes for edges in rounds for edge in edges)
            job.charge("collective_bytes_submitted", size)
            self._emit(job, "serving_collective", kind=kind, bytes=size)
            name = f"{job.row.request_id}:{job.context}:{layer_id}:{kind}"
            submit(self.sim, name, rounds, self._route, complete=lambda _: launch(i + 1),
                   failed=lambda _, reason: fail(reason))
        launch(0)

    @staticmethod
    def _sizes(layer, kind, tp, rank):
        fn = {"kv": layer.kv_block_bytes, "active": layer.active_state_bytes,
              "checkpoint": layer.checkpoint_bytes, "index": layer.index_block_bytes}[kind]
        return fn(tp, rank)

    def _reserve(self, job, objects, owner, layer, kind, pos, rank, device, generation):
        tp = self.instances[owner].tp
        size = self._sizes(layer, kind, tp, rank)
        if not size:
            return None
        nbytes = layer.state_payload_bytes(kind, tp, rank)
        if not 0 < nbytes <= size:
            raise ValueError("invalid state shard physical/logical byte geometry")
        key = StateKey(
            self.profile.model_version,
            f"{self.profile.layout_version}:tp{tp}:pp{self.instances[owner].pp}",
            job.row.sharing_domain, f"{layer.layer_id}/{kind}/{pos}",
            f"{job.row.prefix_signature}/{job.row.request_id}",
            str(rank), generation, device,
        )
        allocation = self.sim.Alloc(device, size, layer.alignment_bytes)
        self.store.reserve(key, owner, allocation=allocation, nbytes=nbytes,
                           mutable=kind != "checkpoint")
        obj = objects[layer.layer_id, kind, pos, rank] = _Object(key, allocation, nbytes)
        self._emit(job, "serving_reserve", state_kind=kind, layer=layer.layer_id, pos=pos,
                   rank=rank, device=device, allocation=allocation, bytes=size, payload_bytes=nbytes)
        return obj

    def _prepare(self, job, instance, layer, rank, device, tokens):
        start, end = job.context, job.context + tokens
        ready_reads, new, updates = [], [], []
        snapshot = None

        def use(kind, pos):
            loc = layer.layer_id, kind, pos, rank
            if loc in job.objects:
                obj = job.objects[loc]
                assert kind != "checkpoint", "a checkpoint is immutable"
                ready_reads.append(obj.key)
                updates.append((kind, obj))
                return obj
            obj = self._reserve(job, job.objects, instance, layer, kind, pos, rank, device, 0)
            if obj:
                new.append((kind, obj))
            return obj

        if layer.kind is LayerKind.LINEAR:
            use("active", 0)
            interval = layer.checkpoint_interval_tokens
            if interval and end % interval == 0:
                loc = layer.layer_id, "checkpoint", end, rank
                assert loc not in job.objects, "checkpoint already written"
                snapshot = self._reserve(job, job.objects, instance, layer, "checkpoint",
                                         end, rank, device, 0)
        else:
            width = layer.block_tokens
            before = max(0, start + 1 - layer.window_tokens) if layer.kind is LayerKind.SWA else 0
            for pos in range(before // width, start // width):
                for kind in ("kv", "index"):
                    if self._sizes(layer, kind, self.instances[instance].tp, rank):
                        ready_reads.append(job.objects[layer.layer_id, kind, pos, rank].key)
            for pos in range(start // width, (end + width - 1) // width):
                use("kv", pos)
                if layer.kind in (LayerKind.SPARSE, LayerKind.CSA):
                    use("index", pos)
        self.store.assert_ready(tuple(ready_reads), owner=instance)
        return new, updates, snapshot

    def _device(self, job, device, name, *, cube=0, vector=0, reads=0, writes=0, done):
        from math import gcd

        ms = gcd(reads, writes)
        demand = []
        if ms:
            for direction, count in (("read", reads), ("write", writes), ("shared", reads + writes)):
                if count:
                    demand.append((f"hbm:{device}:{direction}", count // ms))
        service = self.topology.compute_duration_ns(device, cube_flops=cube, vector_flops=vector)
        self.sim.device_op(name, claims=((self._streams[device], 1),), compute_ns=service,
                           memory_bytes=ms, demand=demand,
                           request=job.row.request_id, on_complete=lambda _: done())

    def _execute(self, job, instance, layer, device, rank, tokens, plan, done):
        new, updates, snapshot = plan
        for kind, obj in new:
            self.store.begin_write(obj.key)
        for kind, obj in updates:
            self.store.begin_update(obj.key)
        tp = self.instances[instance].tp
        start, end = job.context, job.context + tokens
        costs = layer.compute_cost(tokens, tp, rank, context_tokens=start)
        read, write = costs.hbm_read_bytes, costs.hbm_write_bytes

        def published():
            for kind, obj in new + updates:
                self.store.complete_write(obj.key)
                event = "linear_update" if kind == "active" else "state_write"
                self._emit(job, event, state_kind=kind, layer=layer.layer_id, rank=rank,
                           context_tokens=end, pos=int(obj.key.position_semantics.rsplit("/", 1)[1]),
                           allocation=obj.allocation, append=kind == "kv" and obj in append_new)
            if snapshot:
                self.store.begin_write(snapshot.key)
                def snapshot_ready():
                    self.store.complete_write(snapshot.key)
                    self._emit(job, "checkpoint_ready", layer=layer.layer_id, rank=rank,
                               boundary=end, allocation=snapshot.allocation)
                    done()
                # Snapshot requires the local recurrent output for this exact boundary.
                checkpoint_read = self._sizes(layer, "active", tp, rank)
                checkpoint_write = self._sizes(layer, "checkpoint", tp, rank)
                job.charge("checkpoint_hbm_read_bytes", checkpoint_read)
                job.charge("checkpoint_hbm_write_bytes", checkpoint_write)
                self._device(job, device, f"checkpoint:{layer.layer_id}", reads=checkpoint_read,
                             writes=checkpoint_write, done=snapshot_ready)
            else:
                done()

        append_new = {obj for _, obj in new}
        if layer.kind not in (LayerKind.SPARSE, LayerKind.CSA):
            job.charge(f"{layer.kind.value}_hbm_read_bytes", read)
            job.charge(f"{layer.kind.value}_hbm_write_bytes", write)
            self._device(job, device, f"layer:{layer.layer_id}", cube=costs.cube_work,
                         vector=costs.vector_work, reads=read, writes=write, done=published)
            return

        width = layer.block_tokens
        index_read = sum((point + width - 1) // width for point in range(start + 1, end + 1))
        index_read *= layer.index_block_bytes(tp, rank)
        index_write = ((end + width - 1) // width - start // width) * layer.index_block_bytes(tp, rank)
        assert 0 <= index_read <= read and 0 <= index_write <= write
        job.charge("sparse_index_hbm_read_bytes", index_read)
        job.charge("sparse_index_hbm_write_bytes", index_write)
        job.charge("sparse_workset_hbm_read_bytes", read - index_read)
        job.charge("sparse_kv_hbm_write_bytes", write - index_write)

        def reveal():
            from random import Random

            # IDs are synthesized *now*, after the index operation. The RNG
            # seed keys only this request and current position, never output
            # length, future events or a previous query's selected IDs.
            logical_queries = tuple(range(start + 1, end + 1))
            for index in logical_queries:
                count = (index + width - 1) // width
                salt = f"{self.sim.record.seed}:{job.row.request_id}:{layer.layer_id}:{index}"
                draw = Random(int.from_bytes(sha256(salt.encode()).digest(), "big"))
                chosen = sorted(draw.sample(range(count), min(count, layer.top_k_blocks)))
                if rank == 0:
                    self._emit(job, "sparse_selection", layer=layer.layer_id, query=index,
                               block_count=count, selected_blocks=chosen)
                if layer.kv_block_bytes(tp, rank):
                    assert all((layer.layer_id, "kv", pos, rank) in job.objects for pos in chosen)
            job.selected[layer.layer_id, rank] = end
            self._device(job, device, f"layer:{layer.layer_id}", cube=costs.cube_work,
                         reads=read - index_read, writes=write - index_write, done=published)

        def indexed():
            prev = job.selected.get((layer.layer_id, rank), 0)
            assert prev == start, "sparse choice must be current, never from a future query"
            reveal()
        self._device(job, device, f"index:{layer.layer_id}", vector=costs.vector_work,
                     reads=index_read, writes=index_write, done=indexed)

    def _retire(self, obj):
        self.store.tombstone(obj.key)
        self.sim.Free(obj.allocation)

    def _swa_reclaim(self, job, boundary, *, consumer_done):
        # P3 has exactly one in-request dependency chain. Any future sharing
        # requires leases; TruthState independently blocks all held objects.
        assert consumer_done and boundary == job.context, "SWA reclamation before consumer completion"
        for layer in self.profile.layers:
            if layer.kind is not LayerKind.SWA:
                continue
            limit = max(0, boundary - layer.window_tokens)
            for loc, obj in tuple(job.objects.items()):
                if loc[0] == layer.layer_id and (loc[2] + 1) * layer.block_tokens <= limit:
                    assert loc[1] == "kv"
                    self._retire(obj)
                    del job.objects[loc]
                    self._emit(job, "swa_reclaim", layer=loc[0], rank=loc[3],
                               block=loc[2], block_end=(loc[2] + 1) * layer.block_tokens,
                               retain_after=limit, completed_boundary=boundary)

    def _step_done(self, job, instance, phase, tokens, batch_done):
        start = job.context
        job.context += tokens
        self._swa_reclaim(job, job.context, consumer_done=True)
        self._emit(job, "serving_step_complete", instance=instance, stage=phase,
                   start_token=start, end_token=job.context)
        if phase == "prefill":
            if job.context < job.row.input_tokens:
                self._enqueue(job, phase)
            elif job.row.prefill_instance != job.row.decode_instance:
                self._handoff(job)
            else:
                self._enqueue(job, "decode")
        else:
            job.tokens_ns.append(self.sim.now_ns)
            self._emit(job, "token", index=len(job.tokens_ns) - 1)
            if len(job.tokens_ns) == job.row.output_tokens:
                self._finish(job, "completed")
            else:
                self._enqueue(job, "decode")
        batch_done()

    def _fail_step(self, job, batch_done, reason):
        self._finish(job, "rejected", reason)
        batch_done()

    def _finish(self, job, state, reason=None):
        for obj in job.objects.values():
            self._retire(obj)
        job.objects.clear()
        job.state, job.reason, job.finish_ns = state, reason, self.sim.now_ns
        self._emit(job, "request_finish", status=state, reason=reason)

    @staticmethod
    def _offsets(intervals):
        offset = 0
        for lo, hi in intervals:
            yield lo, hi, offset
            offset += hi - lo

    def _handoff(self, job):
        from collections import defaultdict

        source, target = job.row.prefill_instance, job.row.decode_instance
        p, d = self.instances[source], self.instances[target]
        reshard = (p.tp, p.pp, p.ep) != (d.tp, d.pp, d.ep)
        source_objects, targets = job.objects, {}
        parts = []
        pack_bytes, unpack_bytes = defaultdict(int), defaultdict(int)
        temp = []
        job.state = "handover"
        self._emit(job, "serving_handoff", source=source, target=target, reshard=reshard,
                   src_grid=[p.tp, p.pp, p.ep], dst_grid=[d.tp, d.pp, d.ep])
        layers = {layer.layer_id: layer for layer in self.profile.layers}

        def cleanup_targets(*, aborted=False):
            for obj in targets.values():
                if not aborted:
                    self._retire(obj)
                else:
                    self.sim.Free(obj.allocation)
            for h in temp:
                self.sim.Free(h)

        try:
            positions = sorted({loc[:3] for loc in source_objects})
            for layer_id, kind, pos in positions:
                layer = layers[layer_id]
                src_ranges = []
                for rank in range(p.tp) if p.tp != d.tp else ():
                    obj = source_objects.get((layer_id, kind, pos, rank))
                    if obj is not None:
                        intervals = layer.state_shard_intervals(kind, p.tp, rank)
                        src_ranges.extend((lo, hi, offset, obj) for lo, hi, offset
                                          in self._offsets(intervals))
                for rank, device in enumerate(d.ranks(self._stages[target, layer_id])):
                    obj = self._reserve(job, targets, target, layer, kind, pos, rank, device, 1)
                    if obj is None:
                        continue
                    if p.tp == d.tp:
                        producer = source_objects[layer_id, kind, pos, rank]
                        src = producer.key.location_id
                        assert producer.nbytes == obj.nbytes
                        plan = CopyPlan(src, device, obj.nbytes, 0, (), *self._route(src, device))
                        parts.append(ShardTransfer(producer.key, obj.key, plan))
                        pack_bytes[src] += obj.nbytes
                        unpack_bytes[device] += obj.nbytes
                        self._emit(job, "reshard_extent", state_kind=kind, layer=layer_id,
                                   pos=pos, src=src, dst=device, source_offset_bytes=0,
                                   target_offset_bytes=0, bytes=obj.nbytes)
                        continue
                    intervals = layer.state_shard_intervals(kind, d.tp, rank)
                    for lo, hi, offset in self._offsets(intervals):
                        cursor = lo
                        while cursor < hi:
                            # Replicated KV/indices can be obtained from any
                            # covering source. Prefer the longest covering
                            # interval; stable rank order breaks ties.
                            candidates = [r for r in src_ranges if r[0] <= cursor < r[1]]
                            if not candidates:
                                raise ValueError("destination state has uncovered logical bytes")
                            a, b, s_off, producer = max(candidates, key=lambda r: r[1])
                            nbytes = min(b, hi) - cursor
                            src = producer.key.location_id
                            dst_offset = offset + cursor - lo
                            src_offset = s_off + cursor - a
                            plan = CopyPlan(src, device, nbytes, 0, (), *self._route(src, device))
                            parts.append(ShardTransfer(producer.key, obj.key, plan,
                                                       source_offset_bytes=src_offset,
                                                       target_offset_bytes=dst_offset))
                            pack_bytes[src] += nbytes
                            unpack_bytes[device] += nbytes
                            self._emit(job, "reshard_extent", state_kind=kind, layer=layer_id,
                                       pos=pos, src=src, dst=device,
                                       source_offset_bytes=src_offset, target_offset_bytes=dst_offset,
                                       bytes=nbytes)
                            cursor += nbytes
            if reshard:
                for usage in (pack_bytes, unpack_bytes):
                    for device, size in sorted(usage.items()):
                        temp.append(self.sim.Alloc(device, size, 64))
        except MemoryError:
            cleanup_targets()
            self._finish(job, "rejected", "pd_capacity")
            return
        except (ValueError, KeyError) as exc:
            cleanup_targets()
            self._finish(job, "rejected", f"pd_layout_or_route: {exc}")
            return

        def pack_or_unpack(label, usage, done):
            pending = len(usage)
            def finished():
                nonlocal pending
                pending -= 1
                if not pending:
                    done()
            if not pending:
                done()
            for device, size in sorted(usage.items()):
                job.charge(label + "_hbm_bytes", size * 2)
                self._device(job, device, label, reads=size, writes=size, done=finished)

        def ready(ack):
            def acknowledge():
                self._cpu(target, "completion", self._cost("cpu_completion_ns"), "serving_pd_ack",
                          lambda _: self.pd.acknowledge(ack), request=job.row.request_id)
            if reshard:
                pack_or_unpack("reshard_unpack", unpack_bytes, acknowledge)
            else:
                acknowledge()

        def commit(ticket):
            assert ticket == job.ticket
            for obj in source_objects.values():
                self._retire(obj)
            for handle in temp:
                self.sim.Free(handle)
            job.objects = targets
            self._enqueue(job, "decode")

        def abort(ticket):
            cleanup_targets(aborted=True)
            self._finish(job, "rejected", self.pd.failure_reason(ticket) or "pd_aborted")

        def launch():
            # Validate before any backing buffers can be released. Validation
            # errors happen before the PD transaction acquires its hold; all
            # post-hold errors are drained by PD's own abort callback.
            try:
                job.ticket = self.pd.start(job.row.request_id, source, target, parts,
                                           required_targets=tuple(obj.key for obj in targets.values()),
                                           on_ready=ready, on_commit=commit, on_abort=abort,
                                           max_inflight=1)
            except (ValueError, KeyError):
                cleanup_targets()
                self._finish(job, "rejected", "pd_invalid_manifest")
                return
            job.charge("pd_payload_bytes_submitted", sum(p.plan.bytes for p in parts))
            self._emit(job, "pd_payload_manifest", bytes=sum(p.plan.bytes for p in parts),
                       parts=len(parts), targets=len(targets))

        if reshard:
            pack_or_unpack("reshard_pack", pack_bytes, launch)
        else:
            launch()

    def result(self):
        source = {"SyntheticTrace": "synthetic", "RealTrace": "real"}.get(self._trace_type)
        if source is None:
            raise RuntimeError("no open-loop trace submitted")
        rows = []
        for job in self._requests:
            row, tokens = job.row, job.tokens_ns
            if job.state == "not_arrived":
                continue
            ttft = tokens[0] - row.arrival_ns if tokens else None
            tpot = (tokens[-1] - tokens[0]) / (len(tokens) - 1) if len(tokens) > 1 else None
            slo = (job.state == "completed" and ttft <= row.slo.ttft_ns
                   and (tpot is None or tpot <= row.slo.tpot_ns))
            rows.append(dict(
                request_id=row.request_id, trace_source=source, session_id=row.session_id,
                branch_id=row.branch_id, tags=list(row.tags), arrival_ns=row.arrival_ns,
                prefill_instance=row.prefill_instance, decode_instance=row.decode_instance,
                input_tokens=row.input_tokens, emitted_tokens=len(tokens),
                token_ticks_ns=list(tokens), finish_ns=job.finish_ns, status=job.state,
                reason=job.reason, ttft_ns=ttft, tpot_ns=tpot, slo_met=slo,
                ttft_target_ns=row.slo.ttft_ns, tpot_target_ns=row.slo.tpot_ns,
                state_bytes=dict(sorted(job.bytes.items())),
            ))
        return rows

    def summary(self):
        from math import ceil

        rows = self.result()
        completed = [row for row in rows if row["status"] == "completed"]
        def quantiles(key):
            array = sorted(row[key] for row in completed if row[key] is not None)
            return dict(sample_count=len(array),
                        p50=array[ceil(.5 * len(array)) - 1] if array else None,
                        p99=array[ceil(.99 * len(array)) - 1] if array else None)
        elapsed = self.sim.now_ns - min((r["arrival_ns"] for r in rows), default=self.sim.now_ns)
        met = sum(row["slo_met"] for row in rows)
        return dict(
            scenario="p3_open_loop_serving", hardware_profile=self.topology.profile.name,
            first_token_boundary="first_decode_completion", quantiles="nearest_rank_completed_requests",
            trace_source="synthetic" if self._trace_type == "SyntheticTrace" else "real",
            open_loop=True, numerical_model_execution=False, calibrated=False,
            requests=len(rows), completed=len(completed),
            rejected=sum(r["status"] == "rejected" for r in rows),
            pending=sum(r["status"] not in ("completed", "rejected") for r in rows),
            single_token_completed=sum(r["emitted_tokens"] == 1 for r in completed),
            ttft_ns=quantiles("ttft_ns"), tpot_ns=quantiles("tpot_ns"),
            observation_ns=elapsed, slo_met=met, slo_attainment=met / len(rows) if rows else None,
            slo_goodput_rps=met * 10**9 / elapsed if elapsed else None,
            canonical_sha256=self.sim.record.events_hash(), config_sha256=self.sim.record.config_hash,
        )


def lab_smoke(*, seed=43, prefix_probe=None, probe_tier="L0_bare"):
    """An open-loop mixed trace exercising independent colocated and P/D paths."""
    from ..workload.synth import SynthConfig, generate_synthetic

    profile = example_profile()
    cfg = ServingConfig(chunk_tokens=48, max_batch=3, batch_wait_ns=15_000)
    generator = SynthConfig(
        seed=seed, request_count=6, interarrival_ns=40_000,
        short_input_tokens=(40, 52), long_input_tokens=(80, 96), output_tokens=(2, 4),
        long_context_fraction=.5, multiturn_fraction=1, agent_turns=(2, 3),
        shared_prefix_fraction=1, pd_fraction=.6,
    )
    trace = generate_synthetic(generator)
    topology = build_topology("lab-4")
    raw = files("superpod_sim.params").joinpath(PROFILE_FILES["lab-4"]).read_bytes()
    placements = {
        "p": Instance(("npu0", "npu1"), tp=2, ep=2),
        "d": Instance(("npu2",)),
        "e": Instance(("npu3",)),
    }
    sim = SimKernel(seed=seed, config=dict(
        scenario="p3_open_loop_lab4_v1", synthetic_trace=asdict(generator),
        serving=asdict(cfg), profile=asdict(profile),
        topology_sha256=sha256(raw).hexdigest(), trace_sha256=sha256(
            json.dumps(asdict(trace), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        placements={key: asdict(val) for key, val in placements.items()},
        prefix_probe=prefix_probe is not None, probe_tier=probe_tier, calibration=None,
    ))
    runtime = ServingRuntime(sim, topology, profile, placements, config=cfg,
                             prefix_probe=prefix_probe, probe_tier=probe_tier)
    runtime.submit(trace)
    sim.run()
    assert_byte_conservation(sim)
    sim.resources.validate()
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for reproducible evidence")
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    runtime = lab_smoke(seed=args.seed)
    runtime.sim.record.write(args.output)
    report = runtime.summary()
    for name, payload in (("requests.json", runtime.result()), ("summary.json", report)):
        (args.output / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    if report["completed"] != report["requests"] or not report["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
