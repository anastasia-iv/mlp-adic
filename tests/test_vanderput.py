import unittest
from padic_nn.arithmetic import ModRing
from padic_nn.arithmetic.precision import exhaustive_scalar_compatibility
from padic_nn.functions.van_der_put import VanDerPutFunction, ball_indicator


class VanDerPutTests(unittest.TestCase):
    def test_lut_prefix_and_compatibility(self):
        for p, length in ((2, 4), (3, 3), (5, 2)):
            ring = ModRing(p, length)
            function = VanDerPutFunction({m: (3*m+7) % ring.modulus for m in range(ring.modulus)})
            lut = function.lut(ring)
            self.assertTrue(exhaustive_scalar_compatibility(lut, ring))
            for x in range(ring.modulus):
                self.assertEqual(lut[x], function.prefix_evaluate(x, ring))
                for k in range(1, length+1):
                    low = ModRing(p, k)
                    self.assertEqual(lut[x] % low.modulus, function(x % low.modulus, low))

    def test_ball_convention_and_missing_scale(self):
        self.assertEqual([ball_indicator(0, x, 2) for x in range(4)], [1, 0, 1, 0])
        self.assertEqual([ball_indicator(1, x, 2) for x in range(4)], [0, 1, 0, 1])
        self.assertEqual([ball_indicator(2, x, 2) for x in range(4)], [0, 0, 1, 0])
        ring = ModRing(2, 3)
        self.assertFalse(exhaustive_scalar_compatibility([ball_indicator(2, x, 2) for x in range(8)], ring))
