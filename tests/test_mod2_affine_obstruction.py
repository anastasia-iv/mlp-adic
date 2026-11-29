from itertools import product
import unittest
from padic_nn.arithmetic import ModRing
from padic_nn.functions.compatible import square
from padic_nn.metrics.expressivity import affine_boolean_tables, best_truth_table_gap
from padic_nn.models import AffineLayer, ScalarMLP


class AffineObstructionTests(unittest.TestCase):
    def test_all_unary_maps_and_width_two_networks(self):
        ring = ModRing(2, 1)
        tables = affine_boolean_tables(2)
        inputs = list(product((0, 1), repeat=2))
        for unary in product((0, 1), repeat=2):
            a, b = unary[0] ^ unary[1], unary[0]
            self.assertEqual(list(unary), [(a*x+b) % 2 for x in (0, 1)])
            activation = lambda x, r, t=unary: t[x]
            for parameters in product((0, 1), repeat=9):
                first = AffineLayer([parameters[:2], parameters[2:4]], parameters[4:6])
                last = AffineLayer([parameters[6:8]], [parameters[8]])
                model = ScalarMLP([first, last], [activation])
                table = tuple(model(x, ring)[0] for x in inputs)
                self.assertIn(table, tables)
        self.assertEqual(len(tables), 8)
        self.assertEqual(best_truth_table_gap([0, 0, 0, 1], tables), 1)
        self.assertEqual(best_truth_table_gap([1, 1, 1, 0], tables), 1)

    def test_square_is_identity_mod_two(self):
        ring = ModRing(2, 1)
        for x in (0, 1):
            self.assertEqual(square(x, ring), x)
        model = ScalarMLP([AffineLayer([[1, 1], [0, 1]], [0, 1]),
                           AffineLayer([[1, 1]], [1])], [square])
        table = tuple(model(x, ring)[0] for x in product((0, 1), repeat=2))
        self.assertIn(table, affine_boolean_tables(2))
