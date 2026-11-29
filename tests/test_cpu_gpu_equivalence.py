import importlib.util
import random
import unittest

from padic_nn.arithmetic import ModRing


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TorchParityTests(unittest.TestCase):
    def test_cpu_and_supported_cuda(self):
        import torch
        from padic_nn.arithmetic.torch_modular import modular_matmul
        rng = random.Random(31)
        for p, length in ((2, 12), (3, 5), (5, 4)):
            ring = ModRing(p, length)
            left = [[rng.randrange(ring.modulus) for _ in range(8)] for _ in range(3)]
            right = [[rng.randrange(ring.modulus) for _ in range(4)] for _ in range(8)]
            expected = [[sum(left[i][k]*right[k][j] for k in range(8)) % ring.modulus
                         for j in range(4)] for i in range(3)]
            a, b = torch.tensor(left, dtype=torch.int64), torch.tensor(right, dtype=torch.int64)
            cpu = modular_matmul(a, b, ring)
            self.assertEqual(cpu.tolist(), expected)
            with self.assertRaises(TypeError):
                modular_matmul(a.float(), b.float(), ring)
            with self.assertRaises(ValueError):
                modular_matmul(a-2*ring.modulus, b, ring)

    def test_cuda_if_kernel_supported(self):
        import torch
        from padic_nn.arithmetic.torch_modular import modular_matmul
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; no GPU parity claim")
        a = torch.tensor([[1, 2], [3, 0]], dtype=torch.int64)
        try:
            actual = modular_matmul(a.cuda(), a.cuda(), ModRing(2, 2)).cpu()
        except RuntimeError as error:
            if "not implemented" in str(error) or "not supported" in str(error):
                self.skipTest(f"int64 matmul kernel unsupported: {error}")
            raise
        self.assertTrue(torch.equal(actual, modular_matmul(a, a, ModRing(2, 2))))
