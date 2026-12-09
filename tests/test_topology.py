import unittest
from kv950.topology import Route, plan_restore


class TopologyTests(unittest.TestCase):
    def setUp(self):
        self.routes = [
            Route('dram', 'hbm', 'staged', 4, 2, True, 1, 0.5),
            Route('dram', 'hbm', 'unproven', 0.1, 1000),
        ]

    def run_plan(self, lead=0, recompute=20, src='dram', dst='hbm'):
        return plan_restore(self.routes, src, dst, 10000,
                            lead_us=lead, recompute_us=recompute)

    def test_queue_and_share_and_overlap(self):
        self.assertEqual(self.run_plan().exposed_us, 15)
        p = self.run_plan(12)
        self.assertEqual((p.action, p.exposed_us, p.transfer_bytes), ('prefetch', 3, 10000))
        self.assertEqual(self.run_plan(30).exposed_us, 0)

    def test_direction_and_permission(self):
        self.assertEqual(self.run_plan(src='hbm', dst='dram').action, 'recompute')
        with self.assertRaises(ValueError):
            self.run_plan(src='hbm', dst='dram', recompute=None)
        self.assertEqual(self.run_plan().route, 'staged')

    def test_recompute_tie_and_resident(self):
        self.assertEqual(self.run_plan(recompute=15).action, 'recompute')
        self.assertEqual(self.run_plan(dst='dram').transfer_bytes, 0)

    def test_reject_bad_parameters(self):
        for bw in [0, -2, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                Route('hbm', 'dram', 'x', 1, bw)
        with self.assertRaises(ValueError):
            self.run_plan(lead=-1)
