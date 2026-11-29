from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from padic_nn.experiments.architecture_compare import run
from padic_nn.utils.artifacts import file_sha256


class ArtifactTests(unittest.TestCase):
    def test_small_run_is_self_contained_and_checksummed(self):
        config = {"rings": [[2, 3]], "tasks": ["polynomial", "right_shift"],
                  "seeds": [11, 29, 47], "families": ["polynomial"],
                  "optimizers": ["coordinate_digit"], "width": 2, "depth": 1,
                  "budget": 4, "max_samples": 8}
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = run(config, directory)
            required = {"config.yaml", "git_commit.txt", "git_state.json", "source_manifest.json",
                        "environment.json", "dataset_manifest.json", "metrics.jsonl", "final_metrics.json", "checksums.json"}
            self.assertTrue(required.issubset({x.name for x in path.iterdir()}))
            checksums = json.loads((path / "checksums.json").read_text())
            for name, expected in checksums.items():
                self.assertEqual(file_sha256(path / name), expected)
            metrics = json.loads((path / "final_metrics.json").read_text())
            self.assertEqual(len(metrics["rows"]), 6)
            self.assertTrue(all(x["full_training_evaluations"] == 4 for x in metrics["rows"]))
            self.assertTrue(all(x["transfer"]["commutation_violations"] == 0 for x in metrics["rows"]))
