"""Integer policy-only cost estimates. Nothing here schedules or completes work."""

from __future__ import annotations

NS_PER_SECOND = 1_000_000_000
PPM = 1_000_000


def service_ns(size_bytes: int, conservative_bw: int) -> int:
    """ceil(bytes / (bytes/s)) in ns. Zero measured bandwidth is not usable."""
    if size_bytes < 0 or conservative_bw <= 0:
        raise ValueError("need nonnegative bytes and positive observed B/s")
    return (size_bytes * NS_PER_SECOND + conservative_bw - 1) // conservative_bw


def finish_estimate_ns(size_bytes: int, queued_bytes: int, conservative_bw: int,
                       startup_ns: int = 0) -> int:
    """Relative cost with FIFO-like queue proxy; NOT a simulated fence or P99."""
    if min(queued_bytes, size_bytes, startup_ns) < 0:
        raise ValueError("negative cost input")
    return startup_ns + service_ns(queued_bytes + size_bytes, conservative_bw)


def reuse_ppm(histogram, horizon: int, prior_ppm: int) -> int:
    """Fraction of past completed reuse intervals wholly within the horizon.

    Coarse bins that straddle it and the open-ended tail earn no credit.
    This conditional historical frequency is a predictor, not a future label.
    """
    if horizon < 0 or not 0 <= prior_ppm <= PPM:
        raise ValueError("invalid reuse horizon/prior")
    samples = sum(row.sample_count for row in histogram)
    if not samples:
        return prior_ppm
    hot = sum(row.sample_count for row in histogram
              if row.upper_requests is not None and row.upper_requests <= horizon + 1)
    return hot * PPM // samples
