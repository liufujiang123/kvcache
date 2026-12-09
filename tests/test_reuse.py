import unittest

from kv950.reuse import Component, Prefix, PrefixCache


class ReuseTest(unittest.TestCase):
    def setUp(self):
        self.cache = PrefixCache({"layer0:kv", "layer1:state"})
        self.short = Prefix("m1", "tp2", (1, 2))
        self.long = Prefix("m1", "tp2", (1, 2, 3, 4))

    def parts(self, prefix, suffix):
        return (Component(prefix, "layer0:kv", "shared-kv", 32),
                Component(prefix, "layer1:state", suffix, 16))

    def test_incomplete_longer_boundary_falls_back(self):
        self.cache.publish(self.short, self.parts(self.short, "short"))
        with self.assertRaises(ValueError):
            self.cache.publish(self.long, self.parts(self.long, "long")[:1])
        with self.cache.pin_longest(self.long) as hit:
            self.assertEqual(hit[0], self.short)

    def test_mixed_boundary_or_layout_never_used(self):
        with self.assertRaises(ValueError):
            self.cache.publish(self.long, (self.parts(self.long, "long")[0],
                                           self.parts(self.short, "short")[1]))
        self.cache.publish(self.long, self.parts(self.long, "long"))
        for request in (Prefix("m2", "tp2", self.long.tokens),
                        Prefix("m1", "tp4", self.long.tokens),
                        Prefix("m1", "tp2", (1, 2, 5, 4))):
            with self.cache.pin_longest(request) as hit:
                self.assertIsNone(hit)

    def test_pin_and_shared_reclaim(self):
        self.cache.publish(self.short, self.parts(self.short, "short"))
        self.cache.publish(self.long, self.parts(self.long, "long"))
        with self.cache.pin_longest(self.long) as hit:
            self.assertEqual(hit[0], self.long)
            with self.assertRaises(RuntimeError):
                self.cache.reclaim(self.long)
            self.assertEqual(self.cache.reclaim(self.short), 16)
        self.assertEqual(self.cache.reclaim(self.long), 48)
