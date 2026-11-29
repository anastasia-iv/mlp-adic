import unittest
from padic_nn.arithmetic import ModRing
from padic_nn.arithmetic.torch_modular import assert_safe_int64_dot, int64_dot_bound


class OverflowTests(unittest.TestCase):
    def test_pre_modulo_bound(self):
        assert_safe_int64_dot(128, ModRing(2, 12), include_bias=True)
        with self.assertRaises(OverflowError):
            assert_safe_int64_dot(128, ModRing(2, 32), include_bias=True)
        self.assertEqual(int64_dot_bound(2, 4, True), 21)
        ring = ModRing(2, 40)
        value = ring.modulus-1
        # The Python bigint fallback is independent of the int64 restriction.
        self.assertEqual(ring.dot([value]*128, [value]*128), 128)
