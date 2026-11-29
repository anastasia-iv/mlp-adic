from itertools import product
import unittest
from padic_nn.arithmetic import ModRing
from padic_nn.models.boolean_circuits import compile_nand_circuit
from padic_nn.models.gated_resnet import boolean_gate_network


class GatedCircuitTests(unittest.TestCase):
    def test_manual_gates(self):
        ring = ModRing(2, 1)
        for x, y in product((0, 1), repeat=2):
            self.assertEqual(boolean_gate_network("and")([x, y], ring), [x*y])
            self.assertEqual(boolean_gate_network("nand")([x, y], ring), [1-x*y])
            self.assertEqual(boolean_gate_network("xor")([x, y], ring), [x ^ y])
            self.assertEqual(boolean_gate_network("not_x")([x, y], ring), [1-x])

    def test_compiled_xor_and_full_adder(self):
        ring = ModRing(2, 1)
        # Wires: 0=x,1=y,2=carry_in. XOR(x,y) -> wire 6.
        # XOR(wire6,carry_in) -> wire10; carry_out -> wire11.
        gates = [(0, 1), (0, 3), (1, 3), (4, 5),
                 (6, 2), (6, 7), (2, 7), (8, 9), (3, 7)]
        model = compile_nand_circuit(3, gates, [10, 11])
        for x, y, carry in product((0, 1), repeat=3):
            total = x+y+carry
            self.assertEqual(model([x, y, carry], ring), [total % 2, total // 2])
        self.assertEqual(len(model.blocks), len(gates))
        self.assertEqual(len(model.encoder.bias), 3+len(gates))
        with self.assertRaises(ValueError):
            compile_nand_circuit(2, [(0, 2)], [2])
