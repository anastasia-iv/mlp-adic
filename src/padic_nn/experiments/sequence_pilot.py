"""Native modular recurrence pilot (Stage A); no language dataset is required."""

import argparse
import json
import random

from padic_nn.arithmetic import ModRing
from padic_nn.data.synthetic import task_data
from padic_nn.metrics import native_metrics
from padic_nn.models.parameterized import ModelSpace
from padic_nn.training import CoordinateDigitSearch, Trainer
from padic_nn.utils.artifacts import RunArtifacts


def run(config, output_root="results"):
    ring = ModRing(config["p"], config["L"])
    run = RunArtifacts("modular_sequence", config, output_root)
    rows, manifests = [], []
    for seed in config["seeds"]:
        data = task_data("recurrence", ring, seed, config["max_samples"])
        manifests.append(data["manifest"])
        for family in config["families"]:
            space = ModelSpace(family, input_width=2, width=config["width"])
            trainer = Trainer(space, ring, CoordinateDigitSearch(), seed)
            state = trainer.fit(data["train"], config["budget"])
            model = space.build(state.best_parameters, ring)
            rng = random.Random(seed + 99_000)
            predicted, targets = [], []
            for _ in range(config["trajectories"]):
                true = estimate = rng.randrange(ring.modulus)
                target_path, predicted_path = [], []
                for _ in range(config["steps"]):
                    u = rng.randrange(ring.modulus)
                    true = ring.add(ring.mul(true, u), 1)
                    estimate = model([estimate, u], ring)[0]
                    target_path.append(true)
                    predicted_path.append(estimate)
                predicted.append(predicted_path)
                targets.append(target_path)
            row = {"family": family, "seed": seed, "full_training_evaluations": state.full_evaluations,
                   "one_step_test": trainer.evaluate(state.best_parameters, data["test"]),
                   "trajectory": native_metrics(predicted, targets, ring),
                   "steps": config["steps"], "parameter_count": space.parameter_count,
                   "training_seconds": trainer.elapsed_seconds}
            rows.append(row)
            run.log(row)
            trainer.save(run.path / "models" / f"{family}_{seed}.json")
    return run.finish({"rows": rows, "scope": "synthetic recurrence; not language modeling"}, manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_sequence.yaml")
    parser.add_argument("--output-root", default="results")
    args = parser.parse_args()
    from pathlib import Path
    print(run(json.loads(Path(args.config).read_text()), args.output_root))


if __name__ == "__main__":
    main()
