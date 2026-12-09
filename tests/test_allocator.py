import unittest

from kv950.allocator import ElasticAllocator, PagePlan, plan_pages


class ElasticAllocatorTests(unittest.TestCase):
    def test_common_lcm_and_elastic_reassignment(self):
        pool = ElasticAllocator(192, {"kv": 64, "state": 96}, alignment=32, lcm_limit=256)
        self.assertEqual(pool.plan, PagePlan(192, True))
        kv = [pool.allocate("kv") for _ in range(3)]
        self.assertEqual([a.offset for a in kv], [0, 64, 128])
        pool.free(kv[0].id)
        with self.assertRaises(MemoryError):
            pool.allocate("state")
        pool.free(kv[1].id)
        pool.free(kv[2].id)
        self.assertEqual([pool.allocate("state").offset for _ in range(2)], [0, 96])

    def test_fallback_rounding_fragmentation_and_coalescing(self):
        pool = ElasticAllocator(131, {"kv": 17, "state": 33}, alignment=16, lcm_limit=64)
        self.assertEqual(pool.plan, PagePlan(16, False))
        a, b, c, d = [pool.allocate("kv") for _ in range(4)]
        for allocation in (a, c):
            pool.free(allocation.id)
        self.assertEqual(pool.stats()["free_extent_bytes"], 64)
        self.assertEqual(pool.stats()["page_slack_bytes"], 30)
        self.assertEqual(pool.stats()["unassigned_tail_bytes"], 3)
        with self.assertRaises(MemoryError):
            pool.allocate("state")
        pool.free(b.id)
        self.assertEqual(pool.allocate("state").offset, 0)
        pool.free(d.id)

    def test_pending_free_does_not_reuse_in_flight_address(self):
        pool = ElasticAllocator(16, {"kv": 16}, alignment=16)
        first = pool.allocate("kv")
        pool.pin(first.id)
        pool.pin(first.id)
        pool.free(first.id)
        self.assertEqual(pool.stats()["pending_bytes"], 16)
        with self.assertRaises(KeyError):
            pool.pin(first.id)
        pool.unpin(first.id)
        with self.assertRaises(MemoryError):
            pool.allocate("kv")
        pool.unpin(first.id)
        new = pool.allocate("kv")
        self.assertEqual(new.offset, first.offset)
        self.assertNotEqual(new.id, first.id)

    def test_invalid_page_plan(self):
        for sizes, align, limit in (({}, 16, 64), ({"kv": 0}, 16, 64),
                                    ({"kv": 32}, 0, 64), ({"kv": 32}, 32, 16)):
            with self.assertRaises(ValueError):
                plan_pages(sizes, align, limit)
