"""Fixed type slices in the requesting instance; idle foreign slices cannot lend."""
from .alloc_elastic import BaselineAllocation


class StaticAllocation(BaselineAllocation):
    mode = "static"
    reclaim_on_pressure = True  # Trusted side restricts LRU victims to this slice.
