"""Create a paper-friendly figure directly from stored experiment rows."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "padic-nn-fixed-pilot"

    metrics = json.loads((args.run / "final_metrics.json").read_text())
    summary = metrics["summary"]
    groups = {}
    for row in summary:
        groups.setdefault((row["task"], row["p"], row["L"]), []).append(row)
    n_rows = (len(groups)+1)//2
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 4.5*n_rows), squeeze=False)
    for axis, (key, group) in zip(axes.flat, sorted(groups.items())):
        labels = [f"{x['family']}\n{x['optimizer']}" for x in group]
        axis.bar(range(len(group)), [x["mean_test_exact_accuracy"] for x in group])
        axis.set_xticks(range(len(group)), labels, rotation=90, fontsize=7)
        axis.set_ylabel("Held-out exact accuracy; 3-seed mean")
        axis.set_ylim(0, 1.05)
        axis.set_title(f"{key[0]}, p={key[1]}, L={key[2]}")
    for axis in list(axes.flat)[len(groups):]:
        axis.set_visible(False)
    fig.suptitle("Fixed forward-budget synthetic pilot; confidence intervals in metrics")
    fig.tight_layout()
    target = args.run / "figures" / "test_accuracy.png"
    fig.savefig(target, dpi=180)
    fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)
    # Finalize checksums again after generating the figure.
    provenance = {"script": "scripts/make_figures.py",
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "input": "final_metrics.json",
                  "input_sha256": hashlib.sha256((args.run / "final_metrics.json").read_bytes()).hexdigest(),
                  "interpretation": "postprocessing of this run; script may be newer than training commit"}
    (args.run / "figures" / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    checksums = {str(path.relative_to(args.run)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(args.run.rglob("*")) if path.is_file() and path.name != "checksums.json"}
    (args.run / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
