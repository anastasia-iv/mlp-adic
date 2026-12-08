import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from ultraopt.config import load_config


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", default="configs/qwen05_dense_pilot.yaml")
    result.add_argument("--device", default="cuda:0", help="logical device; CUDA_VISIBLE_DEVICES=1 maps physical GPU 1 to cuda:0")
    result.add_argument("--dry-run", action="store_true", help="config metadata only; never loads model weights")
    result.add_argument("--optimizer")
    result.add_argument("--tree")
    result.add_argument("--operator")
    result.add_argument("--lr", type=float)
    result.add_argument("--weight-decay", type=float)
    result.add_argument("--beta", type=float)
    result.add_argument("--seed", type=int)
    result.add_argument("--tree-seed", type=int)
    result.add_argument("--structure-gate")
    result.add_argument("--environment-gate")
    result.add_argument("--mode", choices=["dense_selected", "fixed_A", "train_AB"])
    result.add_argument("--rank", type=int)
    result.add_argument("--lora-alpha", type=int)
    result.add_argument("--precision", choices=["fp32", "bf16"])
    result.add_argument("--data-dir")
    result.add_argument("--baseline-repo")
    result.add_argument("--baseline-license-reviewed", action=argparse.BooleanOptionalAction, default=None)
    result.add_argument("--match-update-rms", action=argparse.BooleanOptionalAction, default=None)
    return result


def config(args):
    cfg = load_config(args.config, {key: getattr(args, key) for key in ("optimizer", "tree", "operator", "lr", "weight_decay", "beta", "seed", "tree_seed", "structure_gate", "environment_gate", "mode", "rank", "lora_alpha", "precision", "data_dir", "baseline_repo", "match_update_rms")})
    if args.baseline_license_reviewed is not None:
        cfg.baseline_options = {**cfg.baseline_options, "license_reviewed": args.baseline_license_reviewed}
    return cfg.validate()


def print_json(obj):
    import json
    from ultraopt.utils.logging import jsonable
    print(json.dumps(jsonable(obj), indent=2, allow_nan=False))


def latest_run(cfg, diagnostic=False):
    import json
    from dataclasses import asdict
    matches = []
    for path in sorted(Path("runs").glob("*/manifest.json")):
        value = json.loads(path.read_text())
        if value["kind"] != "train" or value["status"] not in {"completed", "interrupted"}:
            continue
        candidate = value["config"]
        if diagnostic:
            keys = ("model_id", "model_revision", "mode", "layers", "projections", "rank", "lora_alpha", "seed")
            valid = candidate["optimizer"] == "adamw" and candidate["stage"] == "diagnostic" and all(candidate[k] == getattr(cfg, k) for k in keys)
            valid = valid and all((path.parent/f"checkpoint-{step}.pt").exists() for step in cfg.diagnostic_checkpoints)
        else:
            valid = value["status"] == "interrupted" and candidate == asdict(cfg) and (path.parent/"last.pt").exists()
        if valid:
            matches.append(path.parent)
    if not matches:
        raise FileNotFoundError("no matching completed/interrupted run; no fallback to another configuration")
    return matches[-1]
