import unittest

from kv950.allocator import ElasticAllocator
from kv950.demo import run
from kv950.policy import Admission, eviction_loss_per_byte


class IntegrationTest(unittest.TestCase):
    def test_demo(self):
        result = run()
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["common_boundary"], 6912)
        self.assertEqual(result["replay_tokens"], 138)
        self.assertEqual(result["page_bytes"], 192 * 1024)
        self.assertEqual(result["restore"]["action"], "prefetch")

    def test_no_admission_when_recompute_cheaper(self):
        self.assertIsNone(Admission(5, 20, 22, 1, 3, 4096).priority)
        self.assertIsNone(eviction_loss_per_byte(0, 0))

    def test_aligned_stride_and_reallocation(self):
        pool = ElasticAllocator(24576, {"kv": 4097}, alignment=4096)
        a, b = pool.allocate("kv"), pool.allocate("kv")
        self.assertEqual(b.offset % 4096, 0)
        pool.free(a.id)
        self.assertEqual(pool.allocate("kv").offset, a.offset)
