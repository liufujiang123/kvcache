import unittest
from kv950.replay import RestoreCandidate, choose, page_pressure, restore_sweep


class ReplayTest(unittest.TestCase):
    def test_longest_is_not_always_best(self):
        self.assertEqual([r["chosen_boundary"] for r in restore_sweep()], [6912, 4096, 4096])

    def test_pin_defers_cross_pool_reuse(self):
        self.assertTrue(page_pressure()["blocked_while_pinned"])
        self.assertTrue(page_pressure()["same_page_after_unpin"])

    def test_can_recompute_instead(self):
        self.assertEqual(choose([RestoreCandidate(0, 0, 30),
                                 RestoreCandidate(30, 45, 0)]).boundary, 0)

    def test_negative_cost_rejected(self):
        with self.assertRaises(ValueError):
            choose([RestoreCandidate(0, -1, 1)])
