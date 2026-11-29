from itertools import product
import random
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padic_nn.arithmetic import ModRing


class RingTests(unittest.TestCase):
    def test_small_exhaustive_and_projections(self):
        for p, length in ((2, 1), (2, 2), (2, 3), (3, 2), (5, 1)):
            ring = ModRing(p, length)
            for a, b, c in product(range(ring.modulus), repeat=3):
                self.assertEqual(ring.add(a, b), (a+b) % ring.modulus)
                self.assertEqual(ring.mul(a, b), (a*b) % ring.modulus)
                self.assertEqual(ring.mul(a, ring.add(b, c)), ring.add(ring.mul(a, b), ring.mul(a, c)))
                for k in range(1, length + 1):
                    small = ModRing(p, k)
                    self.assertEqual(ring.project(ring.add(a, b), k), small.add(a % small.modulus, b % small.modulus))
                    self.assertEqual(ring.project(ring.mul(a, b), k), small.mul(a % small.modulus, b % small.modulus))

    def test_1500_random_bigint_matrix_references(self):
        rng = random.Random(124)
        for _ in range(1500):
            ring = ModRing(rng.choice([2, 3, 5, 7]), rng.randrange(1, 12))
            n, m = rng.randrange(1, 7), rng.randrange(1, 5)
            weights = [[rng.randrange(ring.modulus) for _ in range(n)] for _ in range(m)]
            x = [rng.randrange(ring.modulus) for _ in range(n)]
            bias = [rng.randrange(ring.modulus) for _ in range(m)]
            expected = [(sum(a*b for a, b in zip(row, x)) + b) % ring.modulus
                        for row, b in zip(weights, bias)]
            self.assertEqual(ring.affine(weights, x, bias), expected)

    def test_units_and_strict_input(self):
        ring = ModRing(3, 3)
        self.assertEqual(ring.normalize(-1), 26)
        for x in range(27):
            if x % 3:
                self.assertEqual(ring.mul(x, ring.inverse(x)), 1)
            else:
                with self.assertRaises(ValueError):
                    ring.inverse(x)
        for p in (0, 1, 4, 9, 15):
            with self.assertRaises(ValueError):
                ModRing(p, 2)
        with self.assertRaises(ValueError):
            ring.require_element(27)
        with self.assertRaises(TypeError):
            ring.normalize(1.5)
        with self.assertRaises(ValueError):
            ModRing(2, 0)
        with self.assertRaises(ValueError):
            ring.dot([1], [1, 2])
