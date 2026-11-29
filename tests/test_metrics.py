import unittest
from padic_nn.arithmetic import ModRing
from padic_nn.metrics import native_metrics


class MetricTests(unittest.TestCase):
    def test_zero_and_vector_norm(self):
        ring = ModRing(2, 3)
        perfect = native_metrics([[0, 1]], [[0, 1]], ring)
        self.assertEqual(perfect["loss"], 0)
        self.assertEqual(perfect["mean_padic_norm"], 0)
        self.assertEqual(perfect["mean_valuation"], 3)
        result = native_metrics([[0, 4]], [[0, 0]], ring)
        self.assertEqual(result["level_exact_accuracy"], [1, 1, 0])
        self.assertAlmostEqual(result["loss"], 1/3)
        self.assertEqual(result["mean_padic_norm"], .125)
        self.assertEqual(result["mean_max_padic_norm"], .25)
        with self.assertRaises(ValueError):
            native_metrics([[0]], [[0]], ring, [0, 0, 1])
