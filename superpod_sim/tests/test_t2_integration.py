"""Cross-stage test: signed CopyAsync API against the generated resource graph."""

from __future__ import annotations

import pytest

from superpod_sim.experiments.t2_saturation import PROFILES, sample


@pytest.mark.parametrize("profile", PROFILES)
def test_generated_fabric_copy_read_write_conservation(profile):
    first, a = sample(profile, 16, seed=43)
    second, b = sample(profile, 16, seed=43)
    # Full step from P2 route issuance to P1 exact-byte resource accounting.
    # The benchmark helper independently checks HBM/UB legs, real completion
    # notifications, and distinct handles. Wall-clock diagnostics are ignored.
    assert first["ticks_ns"] == second["ticks_ns"]
    assert len(first["ticks_ns"]) == 8 and min(first["ticks_ns"]) > 0
    assert a.record.events_bytes() == b.record.events_bytes()
    assert a.record.events_hash() == b.record.events_hash()
    assert a.record.resource_bytes == b.record.resource_bytes


def test_atlas64_all_ranks_active():
    # Same route bridge, now activating every rank in one modeled cabinet.
    pairs = tuple((f"npu{i}", f"npu{(i + 1) % 64}") for i in range(64))
    result, sim = sample("atlas950-64", 64, seed=43, pairs=pairs)
    assert len(result["ticks_ns"]) == 128
    assert len({key for key in sim.record.resource_bytes if key.startswith("ub:")}) == 128
