from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from .statistics import describe, paired
from ..utils.logging import write_json


def aggregate(root="runs", output="reports/results/aggregate.json"):
    groups, raw, pilot = defaultdict(list), [], defaultdict(list)
    excluded = []
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        result_path = path.parent/"results.json"
        if manifest["kind"] != "train" or manifest.get("benchmark_eligible", True) is False or manifest["status"] != "completed" or not result_path.exists():
            excluded.append(str(path.parent))
            continue
        result = json.loads(result_path.read_text())
        if not result.get("budget_completed"):
            excluded.append(str(path.parent))
            continue
        cfg = manifest["config"]
        row = {"run_dir": str(path.parent), "config": cfg, "data_sha": manifest["data_sha"], "source_sha": manifest["source_sha"],
               "validation_nll": result["validation"]["nll"], "test_nll": result["test"]["nll"], "elapsed": result["elapsed"], "tokens": result["tokens"]}
        raw.append(row)
        env = manifest.get("environment", {})
        environment_signature = {k: env.get(k) for k in ("python", "packages", "cuda_build", "device", "gpu")}
        # All knobs except seed and bookkeeping must agree within one summary.
        key_cfg = {k: v for k, v in cfg.items() if k not in {"seed", "source_audit", "structure_gate", "environment_gate"}}
        key_base = {"data_sha": manifest["data_sha"], "source_sha": manifest["source_sha"], "environment": environment_signature}
        key = json.dumps({"config": key_cfg, **key_base}, sort_keys=True)
        groups[key].append(row)
        if cfg["stage"] == "pilot":
            search_cfg = {k: v for k, v in key_cfg.items() if k != "lr"}
            pilot[json.dumps({"config": search_cfg, **key_base}, sort_keys=True)].append(row)
    summaries = []
    for key, rows in groups.items():
        seeds = [r["config"]["seed"] for r in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate condition/seed runs: choose an explicit nonduplicated runs directory")
        summaries.append({"group": json.loads(key), "seeds": seeds, "final_validation_nll": describe([r["validation_nll"] for r in rows]),
                          "final_test_nll": describe([r["test_nll"] for r in rows]), "wall_seconds": describe([r["elapsed"] for r in rows])})
    searches = []
    for key, rows in pilot.items():
        by_lr = defaultdict(list)
        for r in rows:
            by_lr[r["config"]["lr"]].append(r)
        first_cfg = rows[0]["config"]
        expected = set(first_cfg.get("pilot_lr_by_optimizer", {}).get(first_cfg["optimizer"], first_cfg["pilot_lr_candidates"]))
        seed_sets = [set(r["config"]["seed"] for r in observations) for observations in by_lr.values()]
        complete = set(by_lr) == expected and all(s == seed_sets[0] for s in seed_sets)
        means = {lr: sum(r["validation_nll"] for r in v)/len(v) for lr, v in by_lr.items()}
        searches.append({"group": json.loads(key), "equal_lr_budget_complete": complete, "validation_mean_by_lr": means,
                         "selected_lr": min(means, key=means.get) if complete else None, "selection_metric": "final validation NLL only, never test"})
    comparisons = []
    for (key_a, rows_a), (key_b, rows_b) in combinations(groups.items(), 2):
        a, b = json.loads(key_a), json.loads(key_b)
        comparable_keys = ("model_id", "model_revision", "mode", "layers", "projections", "rank", "lora_alpha", "token_budget", "wall_budget_seconds", "sequence_length", "batch_size", "accumulation", "precision", "warmup_tokens")
        if a["data_sha"] != b["data_sha"] or a["source_sha"] != b["source_sha"] or a["environment"] != b["environment"] or any(a["config"][k] != b["config"][k] for k in comparable_keys):
            continue
        if a["config"]["stage"] != "confirm" or b["config"]["stage"] != "confirm":
            continue
        ma = {r["config"]["seed"]: r["validation_nll"] for r in rows_a}
        mb = {r["config"]["seed"]: r["validation_nll"] for r in rows_b}
        if set(ma) & set(mb):
            comparisons.append({"A": a, "B": b, **paired(ma, mb), "warning": "exploratory multiple comparisons; no multiplicity correction or automatic significance declaration"})
    result = {"summaries": summaries, "pilot_searches": searches, "paired_confirmations": comparisons, "runs": raw, "excluded": excluded,
              "equal_compute_warning": "token-matched is not compute-matched: inspect elapsed/calibration/optimizer costs; no interpolated equal-compute claim"}
    write_json(output, result)
    return result
