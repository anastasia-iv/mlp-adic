import json
from pathlib import Path
import tempfile
import unittest

from padic_nn.arithmetic import ModRing
from padic_nn.models.parameterized import ModelSpace
from padic_nn.training import BeamDigitSearch, CoordinateDigitSearch, ExactBruteForce, RandomDigitSearch, Trainer
from padic_nn.data.synthetic import task_data


class CheckpointTests(unittest.TestCase):
    def test_exact_resume_rng_and_all_history(self):
        ring, space = ModRing(2, 4), ModelSpace("polynomial")
        data = task_data("polynomial", ring, 12)
        for optimizer in (RandomDigitSearch, CoordinateDigitSearch, BeamDigitSearch):
            full = Trainer(space, ring, optimizer(), seed=4)
            expected = full.fit(data["train"], 90).to_dict()
            partial = Trainer(space, ring, optimizer(), seed=4)
            partial.fit(data["train"], 37)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.json"
                partial.save(path)
                resumed = Trainer(space, ring, optimizer(), seed=999).load(path)
                actual = resumed.fit(data["train"], 90).to_dict()
                self.assertEqual(actual, expected)
                self.assertEqual(resumed.rng.getstate(), full.rng.getstate())
                with self.assertRaises(ValueError):
                    resumed.fit(data["test"], 100)
                with self.assertRaises(ValueError):
                    Trainer(ModelSpace("affine"), ring, optimizer()).load(path)

    def test_exhaustive_oracle_budget_guard_and_split(self):
        ring = ModRing(2, 1)
        space = ModelSpace("affine", input_width=2)
        data = [([x, y], [x*y]) for x in (0, 1) for y in (0, 1)]
        trainer = Trainer(space, ring, ExactBruteForce())
        with self.assertRaises(ValueError):
            trainer.fit(data, 7)
        result = trainer.fit(data, 8)
        self.assertEqual(result.best_loss, .25)
        self.assertEqual(result.full_evaluations, 8)
        for seed in (11, 29, 47):
            split = task_data("polynomial", ModRing(3, 3), seed)
            sets = [{tuple(x) for x, _ in split[key]} for key in ("train", "validation", "test")]
            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
