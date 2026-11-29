from pathlib import Path
import unittest

from padic_nn.arithmetic import ModRing
from padic_nn.data.tabular import TrainOnlyEncoder, iris_data, reverse_digits
from padic_nn.experiments.tabular_pilot import decode
from padic_nn.metrics.classification import classification_metrics


class TabularTests(unittest.TestCase):
    def test_encoder_does_not_fit_validation_or_test(self):
        ring = ModRing(2, 3)
        encoder = TrainOnlyEncoder.fit([[0.0, 10.0], [2.0, 10.0]])
        self.assertEqual(encoder.quantize([1.0, 999.0], ring), [4, 0])
        self.assertEqual(encoder.quantize([1000.0, -1000.0], ring), [7, 0])
        self.assertEqual(encoder.maximum, [2.0, 10.0])

    def test_stratified_splits_and_manifest(self):
        root = Path(__file__).resolve().parents[1]
        ring = ModRing(2, 3)
        for seed in (11, 29, 47):
            splits, manifest = iris_data(root / "datasets/iris/iris.data", ring, seed)
            groups = [set(manifest["split_row_indices"][name]) for name in ("train", "validation", "test")]
            self.assertEqual([len(group) for group in groups], [90, 30, 30])
            self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
            self.assertEqual(manifest["encoder_fit_row_indices"], manifest["split_row_indices"]["train"])
            for name, count in (("train", 30), ("validation", 10), ("test", 10)):
                self.assertEqual([splits[name]["labels"].count(label) for label in range(3)], [count]*3)
                self.assertTrue(all(0 <= value < ring.modulus for row in splits[name]["quantized"] for value in row))

    def test_decoder_permutation_and_integer_noncompatibility(self):
        ring = ModRing(2, 3)
        for codes in ([0, 1, 2], [2, 0, 1]):
            for label, code in enumerate(codes):
                self.assertEqual(decode(code, ring, codes), label)
        self.assertEqual(0 % 2, 4 % 2)
        self.assertNotEqual(reverse_digits(0, ring) % 2, reverse_digits(4, ring) % 2)
        metrics = classification_metrics([0, 1, 2], [0, 1, 2])
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["macro_f1"], 1)
