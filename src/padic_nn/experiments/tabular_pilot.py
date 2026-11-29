"""Stage C: train-only Iris encoding, fixed native decoder, and real controls."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from padic_nn.arithmetic import ModRing, padic_norm
from padic_nn.data.tabular import iris_data, reverse_digits
from padic_nn.metrics.classification import classification_metrics
from padic_nn.models.parameterized import ModelSpace
from padic_nn.training import CoordinateDigitSearch, Trainer
from padic_nn.training.tabular_controls import fit_real_classifier
from padic_nn.utils.artifacts import RunArtifacts


def decode(output, ring, class_codes):
    """Real ordering of real distances, external to the native core.

    Ties choose the smallest original class index. No ordering of Q_p is used.
    """
    return min(range(len(class_codes)), key=lambda label: (padic_norm(output-class_codes[label], ring), label))


def run(config, output_root="results"):
    ring = ModRing(config["p"], config["L"])
    if len(set(config["seeds"])) < 3:
        raise ValueError("three distinct seeds are required")
    run = RunArtifacts("iris_tabular", config, output_root)
    rows, manifests = [], []
    for seed in config["seeds"]:
        splits, manifest = iris_data(config["data"], ring, seed)
        manifests.append(manifest)
        variants = [(family, "identity") for family in config["families"]] + [("gated", "reverse_digits")]
        for codes in config["class_codes"]:
            if len(codes) != 3 or set(codes) != {0, 1, 2} or ring.modulus < 3:
                raise ValueError("Iris address ablation must permute class codes 0,1,2")
            for family, variant in variants:
                space = ModelSpace(family, input_width=4, width=config["width"])
                datasets = {}
                for name, split in splits.items():
                    values = split["quantized"]
                    if variant == "reverse_digits":
                        values = [[reverse_digits(value, ring) for value in row] for row in values]
                    datasets[name] = [(x, [codes[y]]) for x, y in zip(values, split["labels"])]
                trainer = Trainer(space, ring, CoordinateDigitSearch(), seed)
                state = trainer.fit(datasets["train"], config["budget"])
                code_tag = "".join(str(x) for x in codes)
                tag = f"{family}_{variant}_codes{code_tag}_seed{seed}"
                row = {"tag": tag, "family": family, "input_variant": variant, "class_codes": codes,
                       "seed": seed, "full_training_evaluations": state.full_evaluations,
                       "extra_report_evaluations": 3, "parameter_count": space.parameter_count,
                       "training_seconds": trainer.elapsed_seconds, "optimizer": "coordinate_digit",
                       "loss_type": "native level mismatch to class code",
                       "decoder": "fixed real nearest-p-adic-code readout; original-index tie break",
                       "native_arithmetic_forward": True,
                       "compatible_as_function_of_original_residues": variant == "identity"}
                for name, dataset in datasets.items():
                    output = trainer.predict(state.best_parameters, dataset)
                    prediction = [decode(x[0], ring, codes) for x in output]
                    row[name] = classification_metrics(prediction, splits[name]["labels"])
                trainer.save(run.path / "models" / f"{tag}.json")
                for point in state.history:
                    run.log({"tag": tag, "phase": "training", **point})
                run.log({"phase": "final", **row})
                rows.append(row)
        target_count = ModelSpace("gated", input_width=4, width=config["width"]).parameter_count
        for control in config["real_controls"]:
            result, model = fit_real_classifier(splits, ring, control, seed, config["budget"], target_count)
            row = {"tag": f"float_{control}_seed{seed}", "family": f"float_{control}",
                   "seed": seed, "input_variant": control, "class_codes": None, **result}
            history = row.pop("history")
            from torch import save
            save(model.state_dict(), run.path / "models" / f"{row['tag']}.pt")
            for point in history:
                run.log({"tag": row["tag"], "phase": "training", **point})
            run.log({"phase": "final", **row})
            rows.append(row)
    groups = {}
    for row in rows:
        key = (row["family"], row["input_variant"], tuple(row["class_codes"] or []))
        groups.setdefault(key, []).append(row)
    summary = []
    for (family, variant, codes), group in sorted(groups.items()):
        scores = [row["test"]["accuracy"] for row in group]
        half = 4.302652729911275 * stdev(scores) / len(scores)**.5 if len(scores) == 3 else None
        summary.append({"family": family, "input_variant": variant, "class_codes": codes,
                        "mean_test_accuracy": mean(scores), "mean_test_macro_f1": mean(row["test"]["macro_f1"] for row in group),
                        "ci95_student_t_unclipped": [mean(scores)-half, mean(scores)+half] if half is not None else None,
                        "seeds": [row["seed"] for row in group]})
    return run.finish({"rows": rows, "summary": summary, "LLM_go": False,
                       "scope": "tiny real-data pilot with different objectives and explicit fixed decoder; no advantage claim"}, manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_tabular.yaml")
    parser.add_argument("--output-root", default="results")
    args = parser.parse_args()
    print(run(json.loads(Path(args.config).read_text()), args.output_root))


if __name__ == "__main__":
    main()
