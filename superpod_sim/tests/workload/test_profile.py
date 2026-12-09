from dataclasses import replace

import pytest

from superpod_sim.workload.profile import (
    LayerKind, LayerProfile, MemoryReserves, Quantization, RankMemoryReserves,
    TensorGeometry, TPMode, example_profile,
)


def test_tp_quantization_and_tensor_alignment_include_real_padding():
    # 4-bit nibbles + one 8-bit scale and 4-bit zero point for every
    # group of four elements; partial groups also store full metadata.
    q = Quantization(4, 4, 8, 4)
    assert q.packed_bytes(10) == 5 + 3 + 2
    assert q.packed_bytes(0) == 0
    k = TensorGeometry(5, 5, q)
    v = TensorGeometry(5, 3, Quantization(16))
    layer = LayerProfile("full", LayerKind.FULL, layer_count=2, block_tokens=3,
                         alignment_bytes=8, key=k, value=v)
    assert k.rank_heads(3, 0) == (0, 1)
    assert k.rank_heads(3, 1) == (2, 3)
    assert k.rank_heads(3, 2) == (4,)
    # rank 0: K 30->32 B and V 36->40 B; rank 2: K 18->24 B and V 18->24 B.
    assert layer.kv_block_bytes(3, 0) == 2 * (32 + 40)
    assert layer.kv_block_bytes(3, 2) == 2 * (24 + 24)
    assert layer.state_payload_bytes("kv", 3, 0) == 2 * (30 + 36)
    assert layer.state_payload_bytes("kv", 3, 2) == 2 * (18 + 18)
    with pytest.raises(ValueError, match="byte-packed"):
        layer.state_shard_intervals("kv", 3, 0)
    with pytest.raises(ValueError, match="outside"):
        layer.kv_block_bytes(3, 3)


def test_replicated_kv_counts_every_rank_without_duplicating_logical_coverage():
    single_head = TensorGeometry(1, 3)
    layer = LayerProfile("full", LayerKind.FULL, block_tokens=3, alignment_bytes=16,
                         key=single_head, value=single_head)
    intervals = ((0, 18), (18, 36))
    for rank in range(4):
        assert layer.kv_block_bytes(4, rank) == 64
        assert layer.state_shard_intervals("kv", 4, rank) == intervals
    # An explicit independent sharding policy may leave some ranks empty.
    sharded = replace(single_head, tp_mode=TPMode.SHARD)
    assert sharded.bytes_for(3, 4, 3) == 0


def test_dissimilar_tensors_reshard_by_head_without_moving_alignment_padding():
    k = TensorGeometry(4, 3)
    v = TensorGeometry(4, 5)
    layer = LayerProfile("full", LayerKind.FULL, layer_count=2, block_tokens=3,
                         alignment_bytes=32, key=k, value=v)
    assert layer.state_shard_intervals("kv", 2, 0) == (
        (0, 36), (72, 132), (192, 228), (264, 324),
    )
    assert layer.state_shard_intervals("kv", 4, 3) == (
        (54, 72), (162, 192), (246, 264), (354, 384),
    )
    assert layer.kv_block_bytes(2, 0) == 256


def test_distinct_state_classes_and_working_sets_do_not_conflate_bytes():
    layers = {layer.kind: layer for layer in example_profile().layers}
    full, linear, swa, sparse, csa = (layers[kind] for kind in LayerKind)
    assert linear.kv_block_bytes(2, 0) == 0
    assert linear.active_state_bytes(2, 0) == 512
    assert linear.checkpoint_bytes(2, 0) == 512
    assert linear.compute_cost(1, 2, context_tokens=10_000).memory_bytes == 1024
    assert full.compute_cost(1, 2, context_tokens=10_000).hbm_read_bytes > (
        swa.compute_cost(1, 2, context_tokens=10_000).hbm_read_bytes
    )
    for layer in (sparse, csa):
        kv_bytes = layer.kv_block_bytes(2, 0)
        index_bytes = layer.index_block_bytes(2, 0)
        assert index_bytes > 0
        assert layer.max_selected_kv_bytes(1024, 2) == 2 * kv_bytes
        assert layer.compute_cost(1, 2, context_tokens=1023).hbm_read_bytes == (
            2 * kv_bytes + 64 * index_bytes
        )
    assert csa.kv_block_bytes(2) < sparse.kv_block_bytes(2)


def test_weights_graph_workspace_and_communication_are_not_state_storage():
    profile = replace(
        example_profile(), reserves=MemoryReserves(21, 12, 7),
        rank_reserves=(RankMemoryReserves(2, 1, MemoryReserves(44, 12, 11), pp_stage=1),),
    )
    assert profile.state_budget(100, 2, 1) == 60
    assert profile.state_budget(100, 2, 1, pp_stage=1) == 33
    assert profile.state_budget(40) == 0
    with pytest.raises(ValueError, match="exceed"):
        profile.state_budget(39)
