"""Create a paper-friendly figure directly from stored experiment rows."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = json.loads((args.run / "final_metrics.json").read_text())
    summary = metrics["summary"]
    fig, axis = plt.subplots(figsize=(12, 5))
    labels = [f"{x['task']} p={x['p']} L={x['L']}\n{x['family']} {x['optimizer']}" for x in summary]
    axis.bar(range(len(summary)), [x["mean_test_exact_accuracy"] for x in summary])
    axis.set_xticks(range(len(summary)), labels, rotation=90, fontsize=6)
    axis.set_ylabel("Held-out exact residue accuracy (3-seed mean)")
    axis.set_ylim(0, 1.05)
    axis.set_title("Fixed forward-budget synthetic pilot; no benefit claim")
    fig.tight_layout()
    target = args.run / "figures" / "test_accuracy.png"
    fig.savefig(target, dpi=180)
    plt.close(fig)
    # Finalize checksums again after generating the figure.
    import hashlib
    checksums = {str(path.relative_to(args.run)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(args.run.rglob("*")) if path.is_file() and path.name != "checksums.json"}
    (args.run / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
