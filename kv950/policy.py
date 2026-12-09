"""Value model; estimates must be supplied by a replay trace or measurements."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Admission:
    expected_uses: float
    incremental_recompute_us: float
    exposed_restore_us: float
    reshard_us: float
    publish_us: float
    additional_bytes: int

    def __post_init__(self):
        values = (self.expected_uses, self.incremental_recompute_us,
                  self.exposed_restore_us, self.reshard_us, self.publish_us)
        if (any(not isfinite(x) or x < 0 for x in values) or
            type(self.additional_bytes) is not int or self.additional_bytes < 0):
            raise ValueError("invalid admission cost")

    @property
    def net_us(self):
        return self.expected_uses * (
            self.incremental_recompute_us - self.exposed_restore_us - self.reshard_us
        ) - self.publish_us

    @property
    def priority(self):
        if self.net_us <= 0:
            return None
        return self.net_us / self.additional_bytes if self.additional_bytes else float("inf")


def eviction_loss_per_byte(lost_us, reclaimed_bytes):
    """Rank by actual physical reclaim, not summed logical references."""
    if (not isfinite(lost_us) or lost_us < 0 or
        type(reclaimed_bytes) is not int or reclaimed_bytes < 0):
        raise ValueError("invalid eviction cost")
    return lost_us / reclaimed_bytes if reclaimed_bytes else None
