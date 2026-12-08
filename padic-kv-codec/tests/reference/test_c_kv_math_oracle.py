"""Mathematical smoke tests; run: python -m unittest -v test_c_kv_math_oracle.py"""

import itertools
import random
import unittest
from c_kv_math_oracle import (
    ProgressiveDecoder, attention, attention_error_upper_bound,
    distance, norm, pack_prefix, plane_bytes, project,
    subtract, unpack_prefix, valuation_difference,
)


class TestMath(unittest.TestCase):
    def test_ultrametric_and_zero(self):
        for p, L in [(2, 4), (3, 3), (5, 2)]:
            q = p ** L
            for a, b, c in itertools.product(range(q), repeat=3):
                self.assertEqual(distance(a, a, p, L), 0.0)
                self.assertEqual(distance(a, b, p, L), distance(b, a, p, L))
                self.assertLessEqual(distance(a, c, p, L), max(distance(a, b, p, L), distance(b, c, p, L)) + 1e-13)

    def test_valuation(self):
        self.assertEqual(valuation_difference(7, 7, 2, 4), 4)
        self.assertEqual(valuation_difference(1, 9, 2, 4), 3)
        self.assertEqual(valuation_difference(2, 3, 2, 4), 0)

    def test_projection_tower(self):
        for p, L in [(2, 5), (3, 4), (5, 2)]:
            vec = (0, 2, p ** L - 1)
            for k in range(L + 1):
                for j in range(k + 1):
                    self.assertEqual(project(project(vec, p, L, k), p, L, j), project(vec, p, L, j))

    def test_pack_unpack_exact(self):
        for p, L, m in [(2, 5, 7), (3, 4, 4), (5, 3, 3)]:
            rng = random.Random(p + L + m)
            for _ in range(40):
                code = tuple(rng.randrange(p ** L) for _ in range(m))
                full = pack_prefix(code, p, L, L)
                self.assertEqual(len(full), L * plane_bytes(p, m))
                for k in range(L + 1):
                    blob = pack_prefix(code, p, L, k)
                    self.assertEqual(full[:len(blob)], blob)
                    self.assertEqual(unpack_prefix(blob, p, m, k), project(code, p, L, k))

    def test_pack_rejects_bad_planes(self):
        with self.assertRaises(ValueError):
            unpack_prefix(b'\xff', 3, 2, 1)

    def test_stage_bound_and_prefix_dependence(self):
        dec = ProgressiveDecoder.random(3, 4, 3, 5, 2.4, 0.4, 71)
        rng = random.Random(12)
        for _ in range(100):
            z = tuple(rng.randrange(dec.p ** dec.L) for _ in range(dec.m))
            for j in range(dec.L):
                self.assertLessEqual(norm(dec.stage(z, j)), dec.C * dec.rho ** j + 1e-12)
            for k in range(dec.L + 1):
                d0 = dec.decode(z, k)
                d1 = dec.decode(project(z, dec.p, dec.L, k), k)
                self.assertEqual(d0, d1)

    def test_truncation_bound(self):
        for p, L in [(2, 6), (3, 4), (5, 3)]:
            dec = ProgressiveDecoder.random(p, L, 3, 4, 2.5, 0.68, 42)
            rng = random.Random(41)
            for _ in range(100):
                z = tuple(rng.randrange(p ** L) for _ in range(3))
                for k in range(L + 1):
                    err = norm(subtract(dec.decode(z, L), dec.decode(z, k)))
                    self.assertLessEqual(err, dec.tail_bound(k) + 1e-11)

    def test_pair_bound(self):
        dec = ProgressiveDecoder.random(2, 5, 2, 3, 1.0, 0.5, 7)
        rng = random.Random(6)
        for k in range(dec.L + 1):
            q = dec.p ** dec.L
            for _ in range(200):
                z = tuple(rng.randrange(q) for _ in range(dec.m))
                prefix = project(z, dec.p, dec.L, k)
                span = dec.p ** (dec.L - k)
                z2 = tuple(t + (dec.p ** k) * rng.randrange(span) for t in prefix)
                self.assertLessEqual(norm(subtract(dec.decode(z, dec.L), dec.decode(z2, dec.L))), dec.pair_bound(k) + 1e-11)

    def test_decoder_invalid_table(self):
        dec = ProgressiveDecoder.random(2, 1, 1, 2, 1.0, 0.5)
        cb = ((( (2.0, 0.0), (0.0, 1.0) ),),)
        with self.assertRaises(ValueError):
            ProgressiveDecoder(2, 1, 1, 2, 1.0, 0.5, cb)
        self.assertEqual(len(dec.decode((1,), 1)), 2)

    def test_attention_bound(self):
        rng = random.Random(123)
        for _ in range(250):
            n, d, dv = 5, 4, 3
            q = [rng.uniform(-1, 1) for _ in range(d)]
            k = [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(n)]
            v = [[rng.uniform(-1, 1) for _ in range(dv)] for _ in range(n)]
            kk = [[x + rng.uniform(-0.15, 0.15) for x in row] for row in k]
            vv = [[x + rng.uniform(-0.15, 0.15) for x in row] for row in v]
            actual = norm(subtract(attention(q, k, v), attention(q, kk, vv)))
            bound = attention_error_upper_bound(q, k, v, kk, vv)
            self.assertLessEqual(actual, bound + 1e-11)


if __name__ == '__main__':
    unittest.main()
