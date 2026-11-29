from itertools import product
import unittest

from padic_nn.arithmetic import ModRing
from padic_nn.models.parameterized import ModelSpace


class PolynomialBaselineTests(unittest.TestCase):
    def test_multivariate_quadratic_contains_product_target(self):
        space = ModelSpace("polynomial", input_width=3)
        self.assertEqual(space.parameter_count, 10)
        coefficients = [0]*10
        coefficients[3] = coefficients[5] = 1  # z and x*y
        for p in (2, 3, 5):
            ring = ModRing(p, 2)
            model = space.build(coefficients, ring)
            for x, y, z in product(range(p), repeat=3):
                self.assertEqual(model([x, y, z], ring), [(x*y+z) % ring.modulus])
