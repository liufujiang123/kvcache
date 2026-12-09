"""Equal total capacity, local and remote pools, type-blind last-touch eviction."""
from .alloc_elastic import BaselineAllocation


class LRUAllocation(BaselineAllocation):
    mode = "lru"
    reclaim_on_pressure = True
