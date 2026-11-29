import importlib.util
import random
import unittest

from padic_nn.arithmetic import ModRing
from padic_nn.models.parameterized import ModelSpace


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TorchModelTests(unittest.TestCase):
    def test_batched_integer_models_match_bigint(self):
        import torch
        from padic_nn.models.torch_native import TorchNativeModel
        rng = random.Random(16)
        for p in (2, 3, 5):
            ring = ModRing(p, 4)
            for family in ("affine", "scalar", "gated"):
                space = ModelSpace(family, input_width=3, width=3, depth=2)
                theta = [rng.randrange(ring.modulus) for _ in range(space.parameter_count)]
                model = space.build(theta, ring)
                vectors = [[rng.randrange(ring.modulus) for _ in range(3)] for _ in range(12)]
                torch_model = TorchNativeModel(model, ring)
                output = torch_model(torch.tensor(vectors, dtype=torch.int64))
                self.assertEqual(output.dtype, torch.int64)
                self.assertEqual(output.tolist(), [model(x, ring) for x in vectors])
                self.assertFalse(list(torch_model.parameters()))
                self.assertTrue(all(buffer.dtype == torch.int64 for buffer in torch_model.buffers()))

    def test_surrogate_exact_forward_and_real_gradient(self):
        import torch
        from padic_nn.training.ste_surrogate import RelaxationSTE
        ring = ModRing(2, 4)
        for family in ("affine", "scalar", "gated", "polynomial", "bilinear"):
            space = ModelSpace(family)
            theta = [i % ring.modulus for i in range(space.parameter_count)]
            model = space.build(theta, ring)
            surrogate = RelaxationSTE(space, ring, theta)
            x = torch.tensor([[0], [1], [3]], dtype=torch.int64)
            output = surrogate(x)
            self.assertEqual(output.detach().tolist(), [[float(y) for y in model(row, ring)] for row in x.tolist()])
            output.sum().backward()
            self.assertIsNotNone(surrogate.master.grad)
            self.assertTrue(torch.isfinite(surrogate.master.grad).all())
            self.assertFalse(surrogate.native_mathematical_optimizer)
