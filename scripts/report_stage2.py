"""Summarize paired G1/G2/G3 results, retaining failures and multiplicity."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from padic_nn.phase2.artifacts import dump
from padic_nn.phase2.statistics import paired, holm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    groups, raw, pairings = defaultdict(dict), [], {}
    for path in args.runs:
        manifest = json.loads((path/"manifest.json").read_text())
        if manifest["status"] != "completed":
            raise ValueError(f"failed/incomplete run {path}; report separately, do not silently discard")
        stage = manifest["config"]["stage"]
        if stage not in {"G1", "G2", "G3"}:
            raise ValueError("this report supports G1/G2/G3; G4/G5 retain their separate raw metric schemas")
        for row in json.loads((path/"results.json").read_text()):
            reference = "coordinate_digit"
            if stage == "G3":
                reference = "scratch"
                last = row["stages"][-1]
                previous = row["stages"][:-1]
                row = {**row, "metrics_best": row["final_metrics"], "space": last["space"],
                       "initialization": "shared_initial_and_precision_protocol", "optimizer": row["variant"],
                       "initial": last["initial"], "seconds": row["total_seconds"],
                       "exact_forwards": row["total_exact_forwards"], "budget_protocol": manifest["config"]["budget"],
                       "history": [{**h, "exact_forwards": sum(s["exact_forwards"] for s in previous)+h["exact_forwards"],
                                    "seconds": sum(s["seconds"] for s in previous)+h["seconds"]} for h in last["history"]]}
            if "metrics_best" not in row:
                continue
            # Never pool equal-wall and equal-forward allocations, smoke and
            # confirmatory runs, or different source/data versions.
            key = json.dumps([row["case"], row["space"], row["initialization"],
                              row.get("budget_protocol"), manifest["source_fingerprint"],
                              manifest["config"].get("smoke_only", False), reference], sort_keys=True)
            pair_key = key, row["pair_id"]
            if pair_key in pairings and pairings[pair_key] != row.get("pairing"):
                raise ValueError("paired teacher/data/initialization hashes differ")
            pairings[pair_key] = row.get("pairing")
            for endpoint, value in (("test_exact", row["metrics_best"]["test"]["ExactAcc"]),
                                    ("seconds", row["seconds"]), ("exact_forwards", row["exact_forwards"])):
                group = groups[key, endpoint]
                group.setdefault(row["optimizer"], {})
                if row["pair_id"] in group[row["optimizer"]]:
                    raise ValueError("duplicate pair ID; do not pool reruns as independent seeds")
                group[row["optimizer"]][row["pair_id"]] = value
            raw.append(row)
    comparisons = []
    for (case, endpoint), methods in groups.items():
        reference = json.loads(case)[-1]
        if reference not in methods:
            continue
        for method, values in methods.items():
            if method != reference:
                comparisons.append({"case": json.loads(case), "endpoint": endpoint, "method": method,
                                    "reference": reference, **paired(values, methods[reference])})
    adjusted = holm([row["p_value"] for row in comparisons])
    for row, pvalue in zip(comparisons, adjusted):
        row["holm_p_value_all_reported_comparisons"] = pvalue
    dump(args.output, {"raw_runs": raw, "comparisons": comparisons,
                       "multiplicity_family": "all method x configuration x endpoint tests in this report",
                       "budget_warning": "equal-forward and equal-wall runs are separate allocation protocols; report actual costs"})
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(2, 2, figsize=(10, 7))
        for row in raw:
            label = row["optimizer"]
            axes[0, 0].plot([h["exact_forwards"] for h in row["history"]], [h["train_ExactAcc"] for h in row["history"]], alpha=.4)
            axes[0, 1].plot([h["seconds"] for h in row["history"]], [h["train_ExactAcc"] for h in row["history"]], alpha=.4)
            level = row["case"].get("L", row["case"].get("levels", [None])[-1])
            for ax, value in ((axes[1, 0], len(row["initial"])), (axes[1, 1], level)):
                ax.scatter(value, row["metrics_best"]["test"]["ExactAcc"], label=label, alpha=.5)
        for ax, xlabel, ylabel in zip(axes.flat, ("exact forwards (train + validation)", "training seconds", "native parameters", "precision L"),
                                     ("train ExactAcc", "train ExactAcc", "held-out ExactAcc", "held-out ExactAcc")):
            ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(-.02, 1.02))
        figure.tight_layout()
        figure.savefig(args.output.with_suffix(".svg"))


if __name__ == "__main__":
    main()
