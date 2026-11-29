from math import comb
import random
import unittest

from padic_nn.arithmetic import ModRing
from padic_nn.arithmetic.precision import exhaustive_scalar_compatibility
from padic_nn.functions.mahler import MahlerFunction, floor_log_p


class MahlerTests(unittest.TestCase):
    def test_integer_reference_and_compatibility(self):
        rng = random.Random(52)
        for p, length in ((2, 4), (3, 3), (5, 2)):
            ring = ModRing(p, length)
            coefficients = [rng.randrange(ring.modulus) for _ in range(12)]
            function = MahlerFunction(coefficients)
            for x in range(ring.modulus):
                expected = coefficients[0] + sum(p**floor_log_p(n, p) * coefficients[n] * comb(x, n)
                                                  for n in range(1, len(coefficients)))
                self.assertEqual(function(x, ring), expected % ring.modulus)
                for k in range(1, length + 1):
                    self.assertEqual(function(x, ring) % p**k, function(x % p**k, ModRing(p, k)))
            self.assertTrue(exhaustive_scalar_compatibility(function.lut(ring), ring))

    def test_missing_scale_counterexample(self):
        ring = ModRing(2, 3)
        self.assertFalse(exhaustive_scalar_compatibility([comb(x, 2) % 8 for x in range(8)], ring))
        with self.assertRaises(ValueError):
            ring.inverse(2)  # No ring division by 2! is legal.
