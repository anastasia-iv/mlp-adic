import json
from pathlib import Path
from .run_reader import read_events


def plots(root="runs", output="reports/results/figures"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    figures = {name: plt.subplots() for name in ("val_vs_tokens", "val_vs_time", "update_rms", "throughput", "memory", "lr_sensitivity", "structure", "random_tree_distribution")}
    random_errors = []
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        cfg = manifest["config"]
        label = f"{cfg['optimizer']}/{cfg['tree']}/lr={cfg['lr']}/s={cfg['seed']}"
        eligible = manifest.get("benchmark_eligible", True) and manifest["status"] == "completed" and cfg["stage"] != "regression"
        rows = read_events(path.parent) if manifest["kind"] == "train" and eligible else []
        training = [r for r in rows if r.get("event") == "train"]
        evaluation = [r for r in rows if r.get("event") in {"train", "final"} and "validation" in r]
        # A final record includes final checkpoint/evaluation wall costs. Prefer
        # it to the earlier same-token training record, rather than plot two NLLs.
        evaluation = list({r["tokens"]: r for r in evaluation}.values())
        for name, x in (("val_vs_tokens", "tokens"), ("val_vs_time", "elapsed")):
            if evaluation:
                figures[name][1].plot([r[x] for r in evaluation], [r["validation"]["nll"] for r in evaluation], label=label)
        if training:
            x = [r["tokens"] for r in training]
            figures["update_rms"][1].plot(x, [sum(u["rms"] for u in r["updates"])/len(r["updates"]) for r in training], label=label)
            figures["throughput"][1].plot(x, [r["tokens"]/max(r["elapsed"], 1e-12) for r in training], label=label)
            figures["memory"][1].plot(x, [r["peak_cuda_allocated_bytes"]/2**30 for r in training], label=label)
        result = path.parent/"results.json"
        if result.exists() and eligible and manifest["kind"] == "train":
            r = json.loads(result.read_text())
            if r.get("budget_completed"):
                figures["lr_sensitivity"][1].scatter([cfg["lr"]], [r["validation"]["nll"]], label=label)
        structure = path.parent/"stage2_summary.json"
        if structure.exists():
            r = json.loads(structure.read_text())
            for kind, value in r["mean_heldout_frobenius"].items():
                figures["structure"][1].scatter([kind], [value], label=path.parent.name)
            random_errors += [row["heldout_relative_frobenius"] for row in r["rows"] if row["tree"] == "random_tree"]
    if random_errors:
        figures["random_tree_distribution"][1].hist(random_errors, bins=min(30, len(random_errors)))
    labels = {"val_vs_tokens": ("training loss tokens", "validation NLL"), "val_vs_time": ("wall seconds incl. overhead", "validation NLL"),
              "update_rms": ("training loss tokens", "mean per-matrix actual update RMS"), "throughput": ("training loss tokens", "loss tokens / total wall second"),
              "memory": ("training loss tokens", "peak allocated CUDA GiB"), "lr_sensitivity": ("learning rate", "final validation NLL"),
              "structure": ("control", "heldout relative Frobenius error"), "random_tree_distribution": ("heldout error (correlated heads/checkpoints)", "count")}
    for name, (fig, ax) in figures.items():
        ax.set(xlabel=labels[name][0], ylabel=labels[name][1])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=5)
        if name == "structure":
            ax.tick_params(axis="x", labelrotation=60)
        fig.tight_layout()
        fig.savefig(out/f"{name}.png", dpi=140)
        plt.close(fig)
