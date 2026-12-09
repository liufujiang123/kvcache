import pytest

from superpod_sim.fabric.bandwidth import (
    HIXL_DIRECTIONS, HIXL_SIZES, HIXL_SOURCE, Label, hixl_direction_evidence, load_hixl_curves,
)


def test_hixl_full_pinned_protocol_direction_and_concurrency_tables():
    curves = load_hixl_curves()
    assert len(curves) == 24
    grouped = {(c.protocol, c.workers) for c in curves}
    assert grouped == {("UB_RTP", None), ("UBOE", 1), ("UBOE", 4)}
    for proto, workers in grouped:
        selected = [c for c in curves if (c.protocol, c.workers) == (proto, workers)]
        assert {c.direction for c in selected} == set(HIXL_DIRECTIONS)
        assert all(tuple(n for n, _ in c.points_Bps) == HIXL_SIZES for c in selected)
        assert all(c.source == HIXL_SOURCE for c in selected)
    by_key = {(c.protocol, c.workers, c.direction): dict(c.points_Bps) for c in curves}
    assert by_key["UBOE", 1, "D2rD"][16 * 1024] == 15.549 * 10**9
    assert by_key["UBOE", 4, "D2rD"][16 * 1024] == 40.617 * 10**9
    assert by_key["UB_RTP", None, "H2rD"][2**30] == 37.559 * 10**9
    assert by_key["UB_RTP", None, "rD2H"][2**30] == 43.431 * 10**9


def test_batch_fit_and_missing_route_bounds_do_not_inject_latency_or_rate():
    curve = next(c for c in load_hixl_curves() if (c.protocol, c.direction) == ("UB_RTP", "D2rD"))
    fit = curve.fit()
    assert fit.fixed_amortized_ns > 0
    assert fit.saturated_Bps == pytest.approx(43.393e9)
    assert fit.throughput_Bps(16 * 1024) < fit.throughput_Bps(128 * 1024)
    assert fit.throughput_Bps(2**30) == fit.saturated_Bps
    measured = hixl_direction_evidence("UB_RTP", "D2rD")
    assert measured.label is Label.MEASURED
    assert measured.unit == "batch_B/s"
    with pytest.raises(ValueError, match="effective"):
        measured.service("B/s")
    with pytest.raises(ValueError, match="effective"):
        measured.service("ns")
    unknown = hixl_direction_evidence("RoCE", "rH2D")
    assert unknown.label is Label.ASSUMED
    assert unknown.bounds[0] < unknown.value < unknown.bounds[1]
