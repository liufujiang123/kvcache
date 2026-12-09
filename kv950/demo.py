"""End-to-end policy walkthrough with deliberately synthetic inputs."""
import json
from dataclasses import asdict
from .allocator import ElasticAllocator
from .policy import Admission
from .reuse import Component, Prefix, PrefixCache
from .topology import Route, plan_restore


def run():
    kib = 1024
    pool = ElasticAllocator(384 * kib, {"full": 64 * kib, "checkpoint": 96 * kib})
    kv = pool.allocate("full")
    state = pool.allocate("checkpoint")
    cache = PrefixCache({"full", "checkpoint"})
    tokens = tuple(range(7050))
    boundary = Prefix("demo-model-r1", "demo-tp1", tokens[:6912])
    cache.publish(boundary, [
        Component(boundary, a.kind, str(a.id), a.payload_bytes) for a in (kv, state)
    ])
    request = Prefix(boundary.model_version, boundary.layout, tokens)
    with cache.pin_longest(request) as hit:
        prefix, components = hit
        nbytes = sum(c.nbytes for c in components)
        route = Route("remote-dram", "local-hbm", "synthetic-copy", 9, 12,
                      validated=True, queue_us=10)
        decision = plan_restore(
            [route], route.src, route.dst, nbytes, lead_us=12, recompute_us=40
        )
        estimate = Admission(2, 40, decision.exposed_us, 0, 4, nbytes)
        return dict(synthetic=True, common_boundary=len(prefix.tokens),
                    replay_tokens=len(tokens)-len(prefix.tokens),
                    page_bytes=pool.plan.page_bytes, restore=asdict(decision),
                    admit=estimate.priority is not None)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
