"""Local dynamic arena: sealed homogeneous pages; only empty pages change type."""
from .alloc_elastic import BaselineAllocation


class DynamicAllocation(BaselineAllocation):
    mode = "dynamic"
    reclaim_on_pressure = True
