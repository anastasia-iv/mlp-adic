import importlib.util
import unittest

from padic_nn.arithmetic.sage_bridge import verify_sage


@unittest.skipUnless(importlib.util.find_spec("sage"), "SageMath unavailable; bigint parity only")
class SageParityTests(unittest.TestCase):
    def test_integer_mod_ring_and_fixed_precision(self):
        for p, precision in ((2, 4), (3, 2), (5, 2)):
            self.assertEqual(verify_sage(p, precision)["status"], "passed")
