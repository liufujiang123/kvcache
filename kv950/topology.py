"""Trace-side transfer policy; no device access or implicit/undirected fabric paths.

An entry describes one *complete*, authorized copy route (including any staging).
Numbers are model inputs, not hardware specifications. Time is in microseconds.
"""
from dataclasses import dataclass
from math import isfinite


def _nonneg(x):
    if not isfinite(x) or x < 0:
        raise ValueError("expected nonnegative finite model input")
    return x


@dataclass(frozen=True)
class Route:
    src: str
    dst: str
    name: str
    latency_us: float
    bandwidth_gbps: float  # decimal GB/s (gigabytes, not gigabits)
    validated: bool = False
    queue_us: float = 0.0
    bandwidth_share: float = 1.0

    def __post_init__(self):
        if not all((self.src, self.dst, self.name)) or self.src == self.dst:
            raise ValueError("need named, distinct endpoints and a route name")
        _nonneg(self.latency_us)
        _nonneg(self.queue_us)
        if not (0 < self.bandwidth_share <= 1 and isfinite(self.bandwidth_gbps)
                and self.bandwidth_gbps > 0 and type(self.validated) is bool):
            raise ValueError("invalid link parameters")

    def copy_us(self, nbytes):
        if not self.validated:
            raise ValueError("unverified route")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError("object bytes must be a positive integer")
        return self.queue_us + self.latency_us + nbytes / (1000 * self.bandwidth_gbps * self.bandwidth_share)


@dataclass(frozen=True)
class Decision:
    action: str
    route: str | None
    exposed_us: float
    transfer_bytes: int


def plan_restore(routes, src, dst, nbytes, *, lead_us, recompute_us):
    """Choose fastest exact restore vs exact recompute (caller establishes legality).

    lead_us is usable prefetch overlap, not a generic time-until-next-request.
    None for recompute_us forbids discarding irreplaceable state. Equal exposed
    times prefer recompute to avoid traffic. Does not model concurrent transfers
    internally: supply measured queue/share for the target load class.
    """
    _nonneg(lead_us)
    if type(nbytes) is not int or nbytes <= 0 or not src or not dst:
        raise ValueError("need valid endpoints and positive byte count")
    if recompute_us is not None:
        _nonneg(recompute_us)
    if src == dst:
        return Decision("resident", None, 0.0, 0)
    candidates = [(r.copy_us(nbytes), r.name) for r in routes
                  if (r.src, r.dst) == (src, dst) and r.validated]
    if candidates:
        elapsed, name = min(candidates)
        exposed = max(0.0, elapsed - lead_us)
        if recompute_us is None or exposed < recompute_us:
            return Decision("prefetch" if lead_us else "restore", name, exposed, nbytes)
    if recompute_us is None:
        raise ValueError("no validated route and no exact recomputation")
    return Decision("recompute", None, recompute_us, 0)
