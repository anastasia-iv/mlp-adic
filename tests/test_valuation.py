import unittest
from itertools import product

from padic_nn.arithmetic import ModRing, padic_valuation, padic_norm, vector_padic_norm


class ValuationTests(unittest.TestCase):
    def test_zero_and_ultrametric(self):
        for p, length in ((2, 4), (3, 3), (5, 2)):
            ring = ModRing(p, length)
            self.assertEqual(padic_valuation(0, ring), length)
            self.assertEqual(padic_norm(0, ring), 0)
            self.assertNotEqual(padic_norm(0, ring), p**(-length))
            for a, b in product(range(ring.modulus), repeat=2):
                self.assertLessEqual(padic_norm(ring.add(a, b), ring), max(padic_norm(a, ring), padic_norm(b, ring)))
                self.assertLessEqual(padic_norm(ring.mul(a, b), ring), padic_norm(a, ring)*padic_norm(b, ring))
                self.assertEqual(padic_valuation(ring.mul(a, b), ring), min(length, padic_valuation(a, ring)+padic_valuation(b, ring)))
            self.assertEqual(vector_padic_norm([0, p, p*p], ring), 1/p)
