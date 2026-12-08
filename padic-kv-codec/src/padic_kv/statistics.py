"""Paired document bootstrap, NOT an independent-token confidence interval."""

from collections import defaultdict
from pathlib import Path
import numpy as np
from .artifacts import read_json, write_json, verify


def paired_nll_bootstrap(records, seed=0, replicates=2000):
    groups = defaultdict(lambda: np.zeros(3))
    for r in records:
        groups[r["document"]] += np.array(
            [r["loss_sum"], r["reference_loss_sum"], r["tokens_predicted"]]
        )
    if len(groups) < 2:
        raise ValueError("at least two independent documents required for bootstrap")
    data = np.stack(list(groups.values()))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sample = data[rng.integers(len(data), size=len(data))].sum(0)
        values.append((sample[0] - sample[1]) / sample[2])
    total = data.sum(0)
    return {
        "nll_gap": float((total[0] - total[1]) / total[2]),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        "independent_documents": len(data),
        "replicates": replicates,
        "bootstrap_seed": seed,
    }


def aggregate(runs, output, seed=0):
    summaries = []
    for directory in runs:
        directory = Path(directory)
        verify(directory)
        metrics = read_json(directory / "metrics.json")
        config = read_json(directory / "config.json")
        item = {
            "run": str(directory),
            "experiment": metrics["experiment"],
            "config": config,
        }
        if metrics["experiment"] == "C-E3":
            item.update(paired_nll_bootstrap(metrics["records"], seed))
            item["token_weighted_nll"] = metrics["token_weighted_nll"]
            item["maximum_resident_cache_and_codecs_bytes"] = max(
                r["cache_bytes"]["total_cache_and_codec_tensor_bytes"]
                for r in metrics["records"]
            )
        else:
            item["note"] = (
                "raw per-document/per-batch metrics retained; no incompatible metric pooling"
            )
        summaries.append(item)
    if Path(output).exists():
        raise FileExistsError("refuse to overwrite aggregate")
    write_json(
        output,
        {
            "status": "completed",
            "runs": summaries,
            "warning": "Per-run document CIs only; 3+ independent training seeds required for final shortlist. Do not treat repeated seeds/documents as independent tokens.",
        },
    )
