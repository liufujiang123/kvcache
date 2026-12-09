"""Attention-state geometry and byte budgets; not a hardware calibration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


def _count(value: object, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def _align(n: int, alignment: int) -> int:
    return _ceil(n, alignment) * alignment


def _tp_rank(tp_size: int, tp_rank: int) -> None:
    _count(tp_size, "tp_size", 1)
    _count(tp_rank, "tp_rank")
    if tp_rank >= tp_size:
        raise ValueError("tp_rank outside TP group")


class LayerKind(StrEnum):
    FULL = "full"
    LINEAR = "linear"
    SWA = "swa"
    SPARSE = "sparse"
    CSA = "csa"


class TPMode(StrEnum):
    SHARD = "shard"
    REPLICATE_WHEN_NEEDED = "replicate_when_needed"
    REPLICATE = "replicate"


@dataclass(frozen=True, slots=True)
class Quantization:
    """Packed value bits and optional packed, per-group scale/zero metadata.

    The last incomplete group stores its actual values plus full metadata.
    Values, scales and zero points are independent byte-rounded streams;
    the surrounding LayerProfile aligns complete allocated tensor regions.
    Backends requiring per-row strides can specify that in the geometry
    rather than assuming arbitrary layouts all use this encoding.
    """

    value_bits: int
    group_elements: int = 0
    scale_bits: int = 0
    zero_point_bits: int = 0

    def __post_init__(self) -> None:
        _count(self.value_bits, "value_bits", 1)
        _count(self.group_elements, "group_elements")
        _count(self.scale_bits, "scale_bits")
        _count(self.zero_point_bits, "zero_point_bits")
        if bool(self.group_elements) != bool(self.scale_bits or self.zero_point_bits):
            raise ValueError("grouped quantization requires group size and metadata bits")

    def packed_bytes(self, elements: int) -> int:
        _count(elements, "elements")
        groups = _ceil(elements, self.group_elements) if self.group_elements else 0
        return (
            _ceil(elements * self.value_bits, 8)
            + _ceil(groups * self.scale_bits, 8)
            + _ceil(groups * self.zero_point_bits, 8)
        )


@dataclass(frozen=True, slots=True)
class TensorGeometry:
    """Elements per head for one logical row of a stored tensor.

    For recurrent state, one row means the whole fixed-size state for
    this head; for KV/index it normally means one token or compressed row.
    SHARD splits contiguous head groups, including uneven TP if configured.
    REPLICATE_WHEN_NEEDED duplicates entire heads if there are fewer heads
    than ranks, as in multi-query KV. This duplication counts on every rank.
    """

    heads: int
    elements_per_head: int
    quantization: Quantization = Quantization(16)
    tp_mode: TPMode = TPMode.REPLICATE_WHEN_NEEDED
    pack_per_row: bool = True

    def __post_init__(self) -> None:
        _count(self.heads, "heads", 1)
        _count(self.elements_per_head, "elements_per_head", 1)
        if not isinstance(self.quantization, Quantization) or not isinstance(self.tp_mode, TPMode):
            raise TypeError("invalid tensor quantization or TP mode")
        if type(self.pack_per_row) is not bool:
            raise TypeError("pack_per_row must be a boolean")

    def rank_heads(self, tp_size: int, tp_rank: int = 0) -> tuple[int, ...]:
        _tp_rank(tp_size, tp_rank)
        if self.tp_mode is TPMode.REPLICATE:
            return tuple(range(self.heads))
        if self.tp_mode is TPMode.REPLICATE_WHEN_NEEDED and tp_size > self.heads:
            return (tp_rank * self.heads // tp_size,)
        base, extra = divmod(self.heads, tp_size)
        start = tp_rank * base + min(tp_rank, extra)
        return tuple(range(start, start + base + (tp_rank < extra)))

    def bytes_for(self, rows: int, tp_size: int, tp_rank: int = 0, *, align: int = 1) -> int:
        _count(rows, "rows")
        _count(align, "align", 1)
        per_row = len(self.rank_heads(tp_size, tp_rank)) * self.elements_per_head
        if self.pack_per_row:
            stored = rows * self.quantization.packed_bytes(per_row)
        else:
            stored = self.quantization.packed_bytes(rows * per_row)
        return _align(stored, align)


@dataclass(frozen=True, slots=True)
class ComputeCost:
    """Synthetic per-rank work units and state traffic, not measured latency."""

    cube_work: int = 0
    vector_work: int = 0
    hbm_read_bytes: int = 0
    hbm_write_bytes: int = 0

    @property
    def memory_bytes(self) -> int:
        return self.hbm_read_bytes + self.hbm_write_bytes


@dataclass(frozen=True, slots=True)
class LayerProfile:
    layer_id: str
    kind: LayerKind
    layer_count: int = 1
    block_tokens: int = 16
    alignment_bytes: int = 64
    key: TensorGeometry | None = None
    value: TensorGeometry | None = None
    active_state: TensorGeometry | None = None
    checkpoint: TensorGeometry | None = None
    index: TensorGeometry | None = None
    window_tokens: int = 0
    top_k_blocks: int = 0
    checkpoint_interval_tokens: int = 0
    compression_ratio: int = 1
    cube_units_per_token: int = 1
    vector_units_per_token: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.layer_id, str) or not self.layer_id:
            raise ValueError("layer_id must be a nonempty string")
        if not isinstance(self.kind, LayerKind):
            raise TypeError("kind must be a LayerKind")
        for name in ("layer_count", "block_tokens", "alignment_bytes", "compression_ratio"):
            _count(getattr(self, name), name, 1)
        for name in ("window_tokens", "top_k_blocks", "checkpoint_interval_tokens",
                     "cube_units_per_token", "vector_units_per_token"):
            _count(getattr(self, name), name)
        for tensor in (self.key, self.value, self.active_state, self.checkpoint, self.index):
            if tensor is not None and not isinstance(tensor, TensorGeometry):
                raise TypeError("layer tensor must be a TensorGeometry")
        if self.kind is LayerKind.LINEAR:
            if self.active_state is None or any(x is not None for x in (self.key, self.value)):
                raise ValueError("linear layer needs fixed active state, not historical KV")
        elif self.key is None or self.value is None or (
            self.active_state is not None or self.checkpoint is not None
            or self.checkpoint_interval_tokens
        ):
            raise ValueError("nonlinear layer needs KV and has no recurrent state")
        if self.kind is LayerKind.SWA:
            _count(self.window_tokens, "SWA window_tokens", 1)
        elif self.window_tokens:
            raise ValueError("only SWA has a window in this profile")
        if self.kind in (LayerKind.SPARSE, LayerKind.CSA):
            _count(self.top_k_blocks, "top_k_blocks", 1)
            if self.index is None:
                raise ValueError("sparse/CSA requires a separately sized index")
        elif self.index is not None or self.top_k_blocks:
            raise ValueError("only sparse/CSA has an index/work set in this profile")
        if self.kind is not LayerKind.CSA and self.compression_ratio != 1:
            raise ValueError("only CSA can change the number of stored rows per block")

    def _bytes(
        self, tensor: TensorGeometry | None, rows: int, tp_size: int, tp_rank: int
    ) -> int:
        _tp_rank(tp_size, tp_rank)
        return 0 if tensor is None else self.layer_count * tensor.bytes_for(
            rows, tp_size, tp_rank, align=self.alignment_bytes
        )

    def kv_block_bytes(self, tp_size: int, tp_rank: int = 0) -> int:
        rows = _ceil(self.block_tokens, self.compression_ratio)
        return self._bytes(self.key, rows, tp_size, tp_rank) + self._bytes(
            self.value, rows, tp_size, tp_rank
        )

    def active_state_bytes(self, tp_size: int, tp_rank: int = 0) -> int:
        return self._bytes(self.active_state, 1, tp_size, tp_rank)

    def checkpoint_bytes(self, tp_size: int, tp_rank: int = 0) -> int:
        return self._bytes(self.checkpoint or self.active_state, 1, tp_size, tp_rank)

    def index_block_bytes(self, tp_size: int, tp_rank: int = 0) -> int:
        return self._bytes(self.index, 1, tp_size, tp_rank)

    def _state_geometry(self, kind: str) -> tuple[int, tuple[TensorGeometry | None, ...]]:
        if kind == "kv":
            return _ceil(self.block_tokens, self.compression_ratio), (self.key, self.value)
        if kind == "active":
            return 1, (self.active_state,)
        if kind == "checkpoint":
            return 1, (self.checkpoint or self.active_state,)
        if kind == "index":
            return 1, (self.index,)
        raise ValueError(f"unknown state kind: {kind}")

    def state_payload_bytes(self, kind: str, tp_size: int, tp_rank: int = 0) -> int:
        """Unaligned rank-local payload, also for layouts that cannot reshard."""
        _tp_rank(tp_size, tp_rank)
        rows, components = self._state_geometry(kind)
        return self.layer_count * sum(
            tensor.bytes_for(rows, tp_size, tp_rank) for tensor in components if tensor is not None
        )

    def state_shard_intervals(
        self, kind: str, tp_size: int, tp_rank: int = 0
    ) -> tuple[tuple[int, int], ...]:
        """Half-open logical payload byte intervals, with no allocation padding.

        The canonical stream orders layers, then component (K before V),
        then head. Intervals represent overlap in logical payload, not
        directly copyable addresses inside a kernel layout. Different ranks
        may cover the same heads (replicas). Cross-head bit packing or group
        metadata makes a byte-preserving reshard invalid and is rejected.
        """
        _tp_rank(tp_size, tp_rank)
        rows, components = self._state_geometry(kind)
        relative = []
        layer_payload = 0
        for tensor in components:
            if tensor is None:
                continue
            elements = tensor.elements_per_head
            packing = tensor.quantization
            if tensor.heads > 1 and (
                elements * packing.value_bits % 8 or (
                    packing.group_elements and (
                        elements % packing.group_elements
                        or elements // packing.group_elements * packing.scale_bits % 8
                        or elements // packing.group_elements * packing.zero_point_bits % 8
                    )
                )
            ):
                raise ValueError("TP reshard requires independently byte-packed heads")
            per_head = (rows * packing.packed_bytes(elements) if tensor.pack_per_row
                        else packing.packed_bytes(rows * elements))
            heads = tensor.rank_heads(tp_size, tp_rank)
            if heads:
                relative.append((layer_payload + heads[0] * per_head,
                                 layer_payload + (heads[-1] + 1) * per_head))
            layer_payload += tensor.heads * per_head
        return tuple(
            (base * layer_payload + start, base * layer_payload + end)
            for base in range(self.layer_count) for start, end in relative
        )

    def max_selected_kv_bytes(self, context_tokens: int, tp_size: int, tp_rank: int = 0) -> int:
        """Size bound for currently selected main-KV blocks, not index storage."""
        _count(context_tokens, "context_tokens")
        if self.kind not in (LayerKind.SPARSE, LayerKind.CSA):
            raise ValueError("selected work set applies only to sparse/CSA")
        count = min(self.top_k_blocks, _ceil(context_tokens, self.block_tokens))
        return count * self.kv_block_bytes(tp_size, tp_rank)

    def compute_cost(
        self, tokens: int, tp_size: int, tp_rank: int = 0, *, context_tokens: int = 0
    ) -> ComputeCost:
        """Per-operation resource proxy, using only already known context length.

        For sparse selection, only the size of the current working set is
        modeled: the trace never supplies identities for a current or future
        query. For SWA, this charges a conservative block-aligned window.
        """
        _count(tokens, "tokens")
        _count(context_tokens, "context_tokens")
        _tp_rank(tp_size, tp_rank)
        if not tokens:
            return ComputeCost()
        state = self.active_state_bytes(tp_size, tp_rank)
        if self.kind is LayerKind.LINEAR:
            reads = writes = tokens * state
        else:
            block_bytes = self.kv_block_bytes(tp_size, tp_rank)
            index_bytes = self.index_block_bytes(tp_size, tp_rank)
            end = context_tokens + tokens
            # Charge block traffic in whole storage units, including writes
            # to a previously allocated partial block.
            touched_blocks = _ceil(end, self.block_tokens) - context_tokens // self.block_tokens
            writes = touched_blocks * (block_bytes + index_bytes)
            reads = 0
            for length in range(context_tokens + 1, end + 1):
                blocks = _ceil(length, self.block_tokens)
                if self.kind is LayerKind.SWA:
                    old = max(0, length - self.window_tokens)
                    reads += (_ceil(length, self.block_tokens) - old // self.block_tokens) * block_bytes
                elif self.kind in (LayerKind.SPARSE, LayerKind.CSA):
                    reads += min(blocks, self.top_k_blocks) * block_bytes + blocks * index_bytes
                else:
                    reads += blocks * block_bytes
        # Work units are deliberately simple configured per-token counts,
        # distributed by rank. They are not per-operator FLOP measurements.
        cube = self.layer_count * self.cube_units_per_token
        vector = self.layer_count * self.vector_units_per_token
        return ComputeCost(
            tokens * (cube // tp_size + (tp_rank < cube % tp_size)),
            tokens * (vector // tp_size + (tp_rank < vector % tp_size)),
            reads, writes,
        )


@dataclass(frozen=True, slots=True)
class MemoryReserves:
    """Bytes already charged on a particular rank, before state allocation."""

    weights_bytes: int = 0
    graph_workspace_bytes: int = 0
    communication_buffer_bytes: int = 0

    def __post_init__(self) -> None:
        for name in ("weights_bytes", "graph_workspace_bytes", "communication_buffer_bytes"):
            _count(getattr(self, name), name)

    @property
    def total_bytes(self) -> int:
        return self.weights_bytes + self.graph_workspace_bytes + self.communication_buffer_bytes


@dataclass(frozen=True, slots=True)
class RankMemoryReserves:
    tp_size: int
    tp_rank: int
    reserves: MemoryReserves
    pp_stage: int = 0

    def __post_init__(self) -> None:
        _tp_rank(self.tp_size, self.tp_rank)
        _count(self.pp_stage, "pp_stage")
        if not isinstance(self.reserves, MemoryReserves):
            raise TypeError("reserves must be configured per-rank bytes")


@dataclass(frozen=True, slots=True)
class ModelProfile:
    model_version: str
    layout_version: str
    layers: tuple[LayerProfile, ...]
    reserves: MemoryReserves = MemoryReserves()
    rank_reserves: tuple[RankMemoryReserves, ...] = ()

    def __post_init__(self) -> None:
        if not all(isinstance(x, str) and x for x in (self.model_version, self.layout_version)):
            raise ValueError("model and layout versions are required")
        if not isinstance(self.layers, tuple) or not self.layers or not all(
            isinstance(layer, LayerProfile) for layer in self.layers
        ):
            raise TypeError("layers must be a nonempty tuple of LayerProfile")
        if len({layer.layer_id for layer in self.layers}) != len(self.layers):
            raise ValueError("duplicate layer or group ID")
        if not isinstance(self.reserves, MemoryReserves) or not isinstance(
            self.rank_reserves, tuple
        ) or not all(isinstance(rank, RankMemoryReserves) for rank in self.rank_reserves):
            raise TypeError("rank reserves must be immutable per-rank records")
        keys = {(r.tp_size, r.tp_rank, r.pp_stage) for r in self.rank_reserves}
        if len(keys) != len(self.rank_reserves):
            raise ValueError("duplicate rank memory reserve")

    def state_budget(
        self, device_bytes: int, tp_size: int = 1, tp_rank: int = 0, *, pp_stage: int = 0
    ) -> int:
        _count(device_bytes, "device_bytes")
        _tp_rank(tp_size, tp_rank)
        _count(pp_stage, "pp_stage")
        reserves = next(
            (r.reserves for r in self.rank_reserves
             if (r.tp_size, r.tp_rank, r.pp_stage) == (tp_size, tp_rank, pp_stage)),
            self.reserves,
        )
        if reserves.total_bytes > device_bytes:
            raise ValueError("fixed weight, graph and communication reserves exceed rank memory")
        return device_bytes - reserves.total_bytes


def example_profile(model_version: str = "synthetic-mixed-v1") -> ModelProfile:
    """Small explicitly synthetic profile for runnable CPU smoke scenarios."""
    kv = TensorGeometry(4, 16)
    state = TensorGeometry(4, 64, Quantization(32))
    index = TensorGeometry(1, 8, Quantization(8))
    return ModelProfile(
        model_version, "synthetic-layout-v1",
        (
            LayerProfile("full", LayerKind.FULL, key=kv, value=kv),
            LayerProfile("linear", LayerKind.LINEAR, active_state=state,
                         checkpoint_interval_tokens=16),
            LayerProfile("swa", LayerKind.SWA, key=kv, value=kv, window_tokens=32),
            LayerProfile("sparse", LayerKind.SPARSE, key=kv, value=kv, index=index,
                         top_k_blocks=2),
            LayerProfile("csa", LayerKind.CSA, key=kv, value=kv, index=index,
                         top_k_blocks=2, compression_ratio=4),
        ),
        MemoryReserves(weights_bytes=1 << 20, graph_workspace_bytes=1 << 18,
                       communication_buffer_bytes=1 << 18),
    )
