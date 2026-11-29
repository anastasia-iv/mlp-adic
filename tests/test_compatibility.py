import random
import unittest
from itertools import product

from padic_nn.arithmetic import ModRing
from padic_nn.arithmetic.precision import commutes_with_projection, exhaustive_scalar_compatibility
from padic_nn.models.parameterized import ModelSpace
from padic_nn.functions.digitwise import DigitwiseTFunction, SparseDigitCircuit


class CompatibilityTests(unittest.TestCase):
    def test_models_parameters_and_inputs_commute(self):
        rng = random.Random(7)
        for p in (2, 3, 5):
            high = ModRing(p, 4)
            for family in ("affine", "scalar", "gated", "bilinear", "polynomial"):
                space = ModelSpace(family, width=3, depth=2)
                for _ in range(10):
                    theta = [rng.randrange(high.modulus) for _ in range(space.parameter_count)]
                    inputs = [[rng.randrange(high.modulus)] for _ in range(10)]
                    high_model = space.build(theta, high)
                    for k in range(1, high.precision+1):
                        small = ModRing(p, k)
                        low_model = space.build([x % small.modulus for x in theta], small)
                        for x in inputs:
                            self.assertEqual([v % small.modulus for v in high_model(x, high)],
                                             low_model([v % small.modulus for v in x], small))

    def test_same_level_compatibility_exhaustive(self):
        ring = ModRing(2, 3)
        for family in ("affine", "scalar", "gated"):
            space = ModelSpace(family, width=2)
            model = space.build(list(range(space.parameter_count)), ring)
            self.assertTrue(exhaustive_scalar_compatibility([model([x], ring)[0] for x in range(8)], ring))

    def test_incompatible_right_shift(self):
        ring = ModRing(2, 3)
        self.assertFalse(exhaustive_scalar_compatibility([x // 2 for x in range(8)], ring))
        self.assertEqual(0 % 2, 2 % 2)
        self.assertNotEqual((0//2) % 2, (2//2) % 2)

    def test_digitwise_table_and_sparse_circuit(self):
        ring = ModRing(2, 3)
        function = lambda x, r: (x[0]*x[1] + x[0]) % r.modulus
        tnet = DigitwiseTFunction.from_compatible_map(function, 2, ring)
        for x in product(range(8), repeat=2):
            self.assertEqual(tnet(x, ring), function(x, ring))
        with self.assertRaises(ValueError):
            DigitwiseTFunction.from_compatible_map(function, 4, ModRing(5, 6))
        sparse = SparseDigitCircuit(1, [[(1, [(0, 0)])], [(1, [(0, 0), (0, 1)])], [(1, [(0, 2)])]])
        self.assertTrue(exhaustive_scalar_compatibility([sparse([x], ring) for x in range(8)], ring))
        bad = SparseDigitCircuit(1, [[(1, [(0, 1)])]])
        with self.assertRaises(ValueError):
            bad([0], ModRing(2, 1))
