import unittest
from padic_nn.arithmetic import ModRing, padic_norm
from padic_nn.models import AffineLayer
from padic_nn.models.causal_mixer import CausalPolynomialMixer


class SequenceTests(unittest.TestCase):
    def test_causality_and_precision(self):
        ring = ModRing(2, 4)
        identity = AffineLayer([[1, 0], [0, 1]], [0, 0])
        mixer = CausalPolynomialMixer(identity, identity, identity)
        sequence = [[1, 3], [2, 5], [7, 2]]
        output = mixer(sequence, ring)
        self.assertEqual(output[:2], mixer(sequence[:2], ring))
        self.assertEqual(output[0], [10, 14])  # (1**2+3**2)*[1,3] mod 16
        for k in range(1, 5):
            low = ModRing(2, k)
            expected = [[x % low.modulus for x in row] for row in output]
            self.assertEqual(mixer([[x % low.modulus for x in row] for row in sequence], low), expected)

    def test_recurrence_nondecreasing_agreement_with_exact_transition(self):
        ring = ModRing(3, 3)
        a, b = 1, 10  # congruent modulo 9
        for u in [2, 7, 0, 13, 4]:
            old_error = padic_norm(ring.sub(a, b), ring)
            a, b = ring.add(ring.mul(a, u), 1), ring.add(ring.mul(b, u), 1)
            self.assertLessEqual(padic_norm(ring.sub(a, b), ring), old_error)
