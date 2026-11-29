import importlib.util
import unittest

from padic_nn.arithmetic import ModRing
from padic_nn.data.synthetic import task_data


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class FloatControlTests(unittest.TestCase):
    def test_controls_are_explicit_and_reproducible(self):
        import torch
        from padic_nn.training.float_controls import fit_float_control
        ring = ModRing(2, 3)
        data = task_data("polynomial", ring, 11)
        rng_before = torch.random.get_rng_state().clone()
        for kind in ("float_raw", "float_digits", "float_gated"):
            a, model_a = fit_float_control(data, ring, kind, 29, 3, 29)
            b, model_b = fit_float_control(data, ring, kind, 29, 3, 29)
            self.assertEqual(a["history"], b["history"])
            self.assertEqual(a["test"], b["test"])
            self.assertEqual(a["full_training_evaluations"], 3)
            self.assertEqual(a["backward_evaluations"], 3)
            self.assertFalse(a["native_arithmetic_forward"])
            self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
