"""Small fixed-budget architecture pilot, with honest negative results."""

from __future__ import annotations

import argparse
import json
import random
from statistics import mean, stdev
import time

from padic_nn.arithmetic import ModRing
from padic_nn.data.noisy_digits import perturb
from padic_nn.data.synthetic import polynomial_target, product_target, task_data
from padic_nn.models.parameterized import ModelSpace
from padic_nn.training import BeamDigitSearch, CoordinateDigitSearch, RandomDigitSearch, Trainer
from padic_nn.utils.artifacts import RunArtifacts


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["task"], row["p"], row["L"], row["family"], row["optimizer"])
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in sorted(groups.items()):
        accuracy = [row["test"]["exact_accuracy"] for row in group]
        # Fixed Student-t 0.975 quantile for the preregistered 3-seed pilot.
        # Wider seed counts use no silently guessed quantile.
        ci = 4.302652729911275 * stdev(accuracy) / len(accuracy)**0.5 if len(accuracy) == 3 else None
        output.append({"task": key[0], "p": key[1], "L": key[2], "family": key[3],
                       "optimizer": key[4], "seeds": [row["seed"] for row in group],
                       "mean_test_exact_accuracy": mean(accuracy),
                       "ci95_student_t_unclipped": [mean(accuracy) - ci, mean(accuracy) + ci] if ci is not None else None,
                       "ci_method": "Student t, df=2, independent seeded runs; descriptive pilot" if ci is not None else "not computed",
                       "mean_training_seconds": mean(row["training_seconds"] for row in group)})
    return output


def precision_transfer(trainer, test, train_ring, task, seed):
    """A zero-digit lift is one arbitrary choice, not recovery of unknown digits."""
    high_ring = ModRing(train_ring.p, train_ring.precision + 1)
    parameters = trainer.state.best_parameters
    low_model = trainer.space.build(parameters, train_ring)
    high_model = trainer.space.build(parameters, high_ring)
    vectors = [x for x, _ in test]
    disagreements = sum([high_ring.project(y, train_ring.precision) for y in high_model(x, high_ring)]
                        != low_model([v % train_ring.modulus for v in x], train_ring) for x in vectors)
    result = {"lift": "zero new parameter digits", "L_eval": high_ring.precision,
              "commutation_violations": disagreements,
              "higher_digits_learned": False,
              "commutation_extra_sample_forwards": 2 * len(vectors)}
    if task in {"polynomial", "product"}:
        from padic_nn.metrics import native_metrics
        target = polynomial_target if task == "polynomial" else product_target
        rng = random.Random(seed + 77_000)
        high_inputs = [[value + train_ring.modulus * rng.randrange(train_ring.p) for value in x] for x in vectors]
        prediction = [high_model(x, high_ring) for x in high_inputs]
        truth = [target(x, high_ring) for x in high_inputs]
        result["zero_lift_higher_precision_test"] = native_metrics(prediction, truth, high_ring)
        result["higher_precision_extra_sample_forwards"] = len(high_inputs)
    return result


def run(config, output_root="results"):
    if len(config["seeds"]) < 3:
        raise ValueError("comparison requires at least three seeds")
    if len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("seeds must be distinct")
    optimizers = {"random_digit": RandomDigitSearch, "coordinate_digit": CoordinateDigitSearch,
                  "beam_digit": BeamDigitSearch}
    run = RunArtifacts("architecture_compare", config, output_root)
    rows, manifests = [], []
    for p, precision in config["rings"]:
        ring = ModRing(p, precision)
        for task in config["tasks"]:
            for seed in config["seeds"]:
                data = task_data(task, ring, seed, config.get("max_samples", 96))
                manifests.append(data["manifest"])
                for family in config["families"]:
                    if family == "polynomial" and data["manifest"]["input_width"] != 1:
                        continue
                    space = ModelSpace(family, data["manifest"]["input_width"], config["width"], config["depth"])
                    for optimizer_name in config["optimizers"]:
                        trainer = Trainer(space, ring, optimizers[optimizer_name](), seed)
                        state = trainer.fit(data["train"], config["budget"])
                        tag = f"{task}_p{p}_L{precision}_{family}_{optimizer_name}_seed{seed}"
                        trainer.save(run.path / "models" / f"{tag}.json")
                        row = {"tag": tag, "task": task, "p": p, "L": precision,
                               "seed": seed, "family": family, "optimizer": optimizer_name,
                               "parameter_count": space.parameter_count,
                               "weight_storage_bytes_packed_lower_bound": (space.parameter_count * (ring.modulus-1).bit_length()+7)//8,
                               "full_training_evaluations": state.full_evaluations,
                               "partial_evaluations": 0, "training_seconds": trainer.elapsed_seconds,
                               "validation_evaluations": 1, "test_evaluations": 1,
                               "train": trainer.evaluate(state.best_parameters, data["train"]),
                               "validation": trainer.evaluate(state.best_parameters, data["validation"]),
                               "test": trainer.evaluate(state.best_parameters, data["test"]),
                               "transfer": precision_transfer(trainer, data["test"], ring, task, seed),
                               "backend": "exact_cpu", "dtype": "python.int",
                               "native_arithmetic_forward": True,
                               "optimizer_is_exact_padic_derivative": False}
                        from padic_nn.metrics.runtime import operation_count
                        row["ring_operations_per_sample_formula"] = operation_count(space)
                        row["training_ring_operations_formula"] = operation_count(space) * len(data["train"]) * state.full_evaluations
                        started = time.perf_counter()
                        for _ in range(20):
                            trainer.predict(state.best_parameters, data["test"])
                        row["inference_samples_per_second"] = 20 * len(data["test"]) / (time.perf_counter() - started)
                        row["extra_train_report_evaluations"] = 1
                        row["inference_timing_evaluations"] = 20
                        model = space.build(state.best_parameters, ring)
                        rng = random.Random(seed + 10_000)
                        row["noise_preserved_prefix_violations"] = []
                        for level in range(1, precision + 1):
                            violations = 0
                            for x, _ in data["test"]:
                                noisy = [perturb(value, ring, level, rng) for value in x]
                                if any((a-b) % p**level for a, b in zip(model(x, ring), model(noisy, ring))):
                                    violations += 1
                            row["noise_preserved_prefix_violations"].append(violations)
                        row["robustness_extra_sample_forwards"] = 2 * precision * len(data["test"])
                        # Keep every objective evaluation, not just the best curve.
                        for point in state.history:
                            run.log({"tag": tag, "phase": "training", **point})
                        run.log({"phase": "final", **row})
                        rows.append(row)
                        print(f"{tag}: test_exact={row['test']['exact_accuracy']:.3f}", flush=True)
                for control in config.get("float_controls", []):
                    from padic_nn.training.float_controls import fit_float_control
                    from torch import save
                    target_count = ModelSpace("gated", data["manifest"]["input_width"], config["width"], config["depth"]).parameter_count
                    result, model = fit_float_control(data, ring, control, seed, config["budget"], target_count)
                    tag = f"{task}_p{p}_L{precision}_{control}_seed{seed}"
                    row = {"tag": tag, "task": task, "p": p, "L": precision, "seed": seed,
                           "family": control, **result}
                    history = row.pop("history")
                    save(model.state_dict(), run.path / "models" / f"{tag}.pt")
                    for point in history:
                        run.log({"tag": tag, "phase": "training", **point})
                    run.log({"phase": "final", **row})
                    rows.append(row)
                    print(f"{tag}: test_exact={row['test']['exact_accuracy']:.3f}", flush=True)
    final = {"status": "pilot", "rows": rows, "summary": summarize(rows),
             "claims": {"p_adic_advantage_established": False,
                        "LLM_go": False,
                        "reason": "synthetic pilot alone cannot establish real-world benefit or cost competitiveness"}}
    path = run.finish(final, manifests)
    print(f"Results: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_polynomial.yaml")
    parser.add_argument("--output-root", default="results")
    args = parser.parse_args()
    # Configs use the JSON subset of YAML and remain dependency-free.
    from pathlib import Path
    run(json.loads(Path(args.config).read_text()), args.output_root)


if __name__ == "__main__":
    main()
