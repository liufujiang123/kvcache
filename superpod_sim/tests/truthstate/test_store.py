from dataclasses import replace

import pytest

from superpod_sim.frozen.engine_api import Lifecycle
from superpod_sim.truthstate.store import StateKey, TruthState


KEY = StateKey("model@1", "tp2", "tenant", "rope-v1", "opaque-prefix", "layer0/rank0", 0, "npu0")


def test_only_legal_lifecycle_and_durable_tombstone():
    ts = TruthState()
    ts.reserve(KEY, "P", nbytes=32)
    assert ts.get(KEY).lifecycle is Lifecycle.RESERVED
    with pytest.raises(ValueError, match="writing"):
        ts.complete_write(KEY)
    ts.begin_write(KEY)
    assert ts.get(KEY).lifecycle is Lifecycle.WRITING
    with pytest.raises(ValueError, match="writers"):
        ts.tombstone(KEY)
    with pytest.raises(AssertionError, match="not ready"):
        ts.pin(KEY)
    ts.complete_write(KEY)
    assert ts.get(KEY).lifecycle is Lifecycle.READY
    ts.tombstone(KEY)
    assert ts.get(KEY).lifecycle is Lifecycle.TOMBSTONE
    with pytest.raises(ValueError, match="never resurrect"):
        ts.reserve(KEY, "P")
    with pytest.raises(ValueError, match="reserved"):
        ts.begin_write(KEY)


def test_monotonic_generation_and_lease_tokens_cannot_release_other_or_later_pins():
    ts = TruthState()
    ts.reserve(KEY, "P")
    ts.begin_write(KEY)
    ts.complete_write(KEY)
    old = ts.pin(KEY)
    second = ts.pin(KEY)
    new = replace(KEY, generation=1)
    with pytest.raises(ValueError, match="still live"):
        ts.reserve(new, "P")
    with pytest.raises(ValueError, match="pinned"):
        ts.tombstone(KEY)
    assert ts.release(old)
    assert not ts.release(old)
    assert ts.get(KEY).pins == 1
    assert ts.release(second)
    ts.tombstone(KEY)
    ts.reserve(new, "P")
    ts.begin_write(new)
    ts.complete_write(new)
    pin = ts.pin(new)
    assert not ts.release(old)
    assert not ts.release(replace(old, key=new))
    assert ts.get(new).pins == 1
    assert ts.release(pin)


@pytest.mark.parametrize("field,value", [
    ("model_version", "model@2"), ("layout_version", "tp4"), ("sharing_domain", "other"),
    ("position_semantics", "rope-v2"), ("prefix_id", "other-prefix"),
    ("shard_id", "layer0/rank1"), ("location_id", "npu1"),
])
def test_different_identity_has_no_implicit_ready_hit(field, value):
    ts = TruthState()
    ts.reserve(KEY, "P")
    ts.begin_write(KEY)
    ts.complete_write(KEY)
    ts.assert_ready((KEY,), owner="P")
    with pytest.raises(AssertionError, match="not ready"):
        ts.assert_ready((replace(KEY, **{field: value}),), owner="P")
    with pytest.raises(AssertionError, match="not ready"):
        ts.assert_ready((KEY,), owner="wrong")


def test_in_place_recurrent_state_update_not_checkpoint_or_pinned():
    ts = TruthState()
    active = replace(KEY, shard_id="linear/active/r0")
    checkpoint = replace(KEY, shard_id="linear/checkpoint/r0")
    ts.reserve(active, "P", "active-buffer", nbytes=32, mutable=True)
    ts.reserve(checkpoint, "P", "checkpoint-buffer", nbytes=32)
    for key in active, checkpoint:
        ts.begin_write(key)
        ts.complete_write(key)
    with pytest.raises(ValueError, match="mutable"):
        ts.begin_update(checkpoint)
    pin = ts.pin(active)
    with pytest.raises(ValueError, match="unpinned"):
        ts.begin_update(active)
    ts.release(pin)
    ts.begin_update(active)
    assert ts.get(active).allocation == "active-buffer"
    with pytest.raises(AssertionError, match="not ready"):
        ts.assert_ready((active,))
    ts.complete_write(active)
    ts.assert_ready((active,))


def test_abort_of_local_write_is_explicit():
    ts = TruthState()
    ts.reserve(KEY, "P")
    ts.begin_write(KEY)
    ts.abort_write(KEY)
    assert ts.get(KEY).lifecycle is Lifecycle.TOMBSTONE
    with pytest.raises(ValueError, match="writing"):
        ts.complete_write(KEY)
