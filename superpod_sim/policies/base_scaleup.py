"""Expose remote bytes as capacity only; fixed startup type slices in every pool."""
from .alloc_elastic import BaselineAllocation


class ScaleupAllocation(BaselineAllocation):
    mode = "scaleup"
    reclaim_on_pressure = True
