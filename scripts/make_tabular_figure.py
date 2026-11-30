"""Plot every Iris seed and mean directly from stored classification metrics."""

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
    plt.rcParams["svg.hashsalt"] = "padic-nn-iris-pilot"
    metrics = json.loads((args.run / "final_metrics.json").read_text())
    summaries = metrics["summary"]
    labels, means, colors = [], [], []
    fig, axis = plt.subplots(figsize=(13, 6))
    for index, summary in enumerate(summaries):
        labels.append(f"{summary['family']}\n{summary['input_variant']}\n{summary['class_codes'] or 'CE'}")
        means.append(summary["mean_test_accuracy"])
        colors.append("#4477aa" if summary["class_codes"] else "#888888")
        rows = [row for row in metrics["rows"] if row["family"] == summary["family"]
                and row["input_variant"] == summary["input_variant"]
                and list(row["class_codes"] or []) == list(summary["class_codes"])]
        axis.scatter([index + offset for offset in (-.12, 0, .12)],
                     [row["test"]["accuracy"] for row in rows], color="black", s=18, zorder=3)
    axis.bar(range(len(means)), means, color=colors, alpha=.75)
    axis.set_xticks(range(len(labels)), labels, rotation=50, ha="right", fontsize=8)
    axis.set_ylabel("Held-out classification accuracy")
    axis.set_ylim(0, 1.05)
    axis.set_title("UCI Iris: mean bars and all three seed scores\nNative level loss / fixed decoder vs ordinary real CE controls")
    fig.tight_layout()
    target = args.run / "figures" / "test_accuracy.png"
    fig.savefig(target, dpi=180)
    fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)
    provenance = {"script": "scripts/make_tabular_figure.py",
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "input_sha256": hashlib.sha256((args.run / "final_metrics.json").read_bytes()).hexdigest()}
    (args.run / "figures" / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    checksums = {str(path.relative_to(args.run)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(args.run.rglob("*")) if path.is_file() and path.name != "checksums.json"}
    (args.run / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
