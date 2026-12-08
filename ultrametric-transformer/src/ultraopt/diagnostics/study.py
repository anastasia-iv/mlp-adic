"""Frozen-trajectory structural study: all tree fitting uses calibration A only."""
from collections import defaultdict
from pathlib import Path
import json
import torch
import time
from ..data.manifests import verify_cache, validate_cache_config, independent_indices
from ..data.packing import load_split
from ..models.loader import load_model
from ..math.tree_projectors import TreeProjectors
from ..math.padic_addresses import distance_matrix
from ..math.preconditioner import normalized_gains
from ..utils.seed import seed_all
from ..utils.logging import Run, sha, write_json, fingerprint
from ..utils.checkpoints import read_checkpoint, restore_trainable
from .sample_gradients import sample_moments
from .tree_builder import make_tree
from .operator_comparison import compare, compare_approximation


def distance_similarity(a, b, p):
    a, b = distance_matrix(a, p), distance_matrix(b, p)
    mask = torch.triu(torch.ones_like(a, dtype=torch.bool), diagonal=1)
    x, y = a[mask].double(), b[mask].double()
    x, y = x-x.mean(), y-y.mean()
    denominator = x.norm()*y.norm()
    return float((x*y).sum()/denominator) if denominator else 0.


def study(cfg, trajectory, device="cpu", root="runs", components=None):
    cfg.validate()
    seed_all(cfg.seed)
    started = time.perf_counter()
    cache_manifest = verify_cache(cfg.data_dir)
    validate_cache_config(cache_manifest, cfg)
    data_sha = sha(Path(cfg.data_dir)/"manifest.json")
    trajectory = Path(trajectory)
    trajectory_manifest = json.loads((trajectory/"manifest.json").read_text())
    if trajectory_manifest["kind"] != "train" or trajectory_manifest["status"] not in {"completed", "interrupted"}:
        raise ValueError("trajectory must be a finalized completed/interrupted training run")
    if trajectory_manifest["source_sha"] != fingerprint():
        raise ValueError("trajectory source code changed; regenerate the baseline trajectory")
    source_cfg = trajectory_manifest["config"]
    for key in ("model_id", "model_revision", "mode", "layers", "projections", "rank", "lora_alpha", "seed"):
        if source_cfg[key] != getattr(cfg, key):
            raise ValueError(f"trajectory/config mismatch: {key}")
    if trajectory_manifest["data_sha"] != data_sha or source_cfg["optimizer"] != "adamw":
        raise ValueError("use a shared baseline AdamW trajectory on the same immutable data")
    model, groups, blocks = components if components is not None else load_model(cfg, device)
    run = Run(cfg, device, root, kind="structure")
    calibration, validation = load_split(cfg.data_dir, "calibration"), load_split(cfg.data_dir, "validation")
    n = cfg.calibration_examples//2
    if len(calibration["input_ids"]) < 2*n:
        raise ValueError("insufficient disjoint calibration A/B examples")
    validation_indices = independent_indices(cache_manifest, "validation", n)
    checksums = json.loads((trajectory/"checksums.json").read_text())
    rows, stability, previous = [], [], {}
    try:
        for step in cfg.diagnostic_checkpoints:
            path = trajectory/f"checkpoint-{step}.pt"
            checkpoint_sha = sha(path)  # once per checkpoint, not once per head/tree
            if checksums.get(path.name) != checkpoint_sha:
                raise ValueError("trajectory checkpoint checksum mismatch")
            payload = read_checkpoint(path, source_cfg, data_sha, trajectory_manifest["source_sha"], step)
            restore_trainable(payload, model)
            A, cross_A = sample_moments(model, groups, blocks, calibration, list(range(n)), device, cfg.precision, full_interhead=True)
            B, cross_B = sample_moments(model, groups, blocks, calibration, list(range(n, 2*n)), device, cfg.precision, full_interhead=True)
            V, _ = sample_moments(model, groups, blocks, validation, validation_indices, device, cfg.precision)
            for key, C in A.items():
                conditions = [("natural_rope", 0), ("contiguous_haar_tree", 0), ("balanced_gradient_tree", cfg.tree_seed)]
                conditions += [("random_tree", seed) for seed in cfg.random_tree_seeds]
                for kind, seed in conditions:
                    addresses = make_tree(kind, len(C), cfg.p, seed, C)
                    tree = TreeProjectors(addresses, cfg.p)
                    row = {"checkpoint": step, "checkpoint_sha": checkpoint_sha, "parameter": key[0], "head": key[1], "tree": kind,
                           "tree_seed": seed, "coefficients": len(tree.ranks), "calibration_A_examples": n, "calibration_B_examples": n,
                           **compare(C, B[key], tree, cfg.probe_seed, cfg.diagnostic_probes),
                           "validation": compare(C, V[key], tree, cfg.probe_seed, cfg.diagnostic_probes)}
                    gains, flags = normalized_gains(row["lambda"], tree.ranks, cfg.rho, cfg.alpha, cfg.beta)
                    row.update(gains=gains.tolist(), gain_flags=flags)
                    if kind == "balanced_gradient_tree":
                        other = make_tree(kind, len(C), cfg.p, seed, B[key])
                        stability.append({"checkpoint": step, "parameter": key[0], "head": key[1],
                                          "calibration_halves_distance_correlation": distance_similarity(addresses, other, cfg.p),
                                          "previous_checkpoint_distance_correlation": distance_similarity(previous[key], addresses, cfg.p) if key in previous else None})
                        previous[key] = addresses
                    rows.append(row)
                # All fitted on A. Full C costs O(m²) storage and O(m³) eigendecomposition
                # for inverse gains, not a budget-matched tree control.
                scalar = torch.eye(len(C), dtype=C.dtype)*C.trace()/len(C)
                budget_diagonal = torch.zeros_like(C.diag())
                bands = TreeProjectors(make_tree("contiguous_haar_tree", len(C), cfg.p), cfg.p).L+1
                for indices in torch.tensor_split(torch.arange(len(C)), bands):
                    budget_diagonal[indices] = C.diag()[indices].mean()
                variants = {"identity_scalar": scalar, "head_block": scalar, "diagonal": torch.diag(C.diag()),
                            "diagonal_budget": torch.diag(budget_diagonal), "full_row_second_moment": C}
                for label, approximation in variants.items():
                    rows.append({"checkpoint": step, "parameter": key[0], "head": key[1], "tree": label, "tree_seed": 0,
                                 "coefficients": 1 if label in {"identity_scalar", "head_block"} else bands if label == "diagonal_budget" else len(C) if label == "diagonal" else len(C)*(len(C)+1)//2,
                                 **compare_approximation(C, B[key], approximation, cfg.probe_seed, cfg.diagnostic_probes),
                                 "validation": compare_approximation(C, V[key], approximation, cfg.probe_seed, cfg.diagnostic_probes)})
            run.log({"event": "checkpoint", "checkpoint": step, "checkpoint_sha": checkpoint_sha,
                     "validation_independent_documents": len(validation_indices), "interhead_calibration_A": cross_A, "interhead_calibration_B": cross_B})
        buckets = defaultdict(list)
        for row in rows:
            buckets[row["tree"]].append(row["heldout_relative_frobenius"])
        means = {k: sum(v)/len(v) for k, v in buckets.items()}
        stable_values = [r["calibration_halves_distance_correlation"] for r in stability]
        temporal = [r["previous_checkpoint_distance_correlation"] for r in stability if r["previous_checkpoint_distance_correlation"] is not None]
        # Conservative operational gate, not a statistical test or proof of H1.
        advantage = means["balanced_gradient_tree"]+cfg.structure_margin < min(means["random_tree"], means["contiguous_haar_tree"])
        stable = bool(stable_values and temporal) and min(sum(stable_values)/len(stable_values), sum(temporal)/len(temporal)) >= .5
        eligible = components is None and trajectory_manifest.get("benchmark_eligible") is True
        recommend_scale = eligible and advantage and stable and len(cfg.diagnostic_checkpoints) >= 2
        summary = {"model_id": cfg.model_id, "data_sha": data_sha, "source_sha": fingerprint(), "benchmark_eligible": eligible, "checkpoint_count": len(cfg.diagnostic_checkpoints),
                   "wall_seconds_including_setup": time.perf_counter()-started,
                   "padded_input_tokens": len(cfg.diagnostic_checkpoints)*(2*n+len(validation_indices))*cfg.sequence_length,
                   "validation_independent_documents_per_checkpoint": len(validation_indices),
                   "probe_seed": cfg.probe_seed, "probe_columns": cfg.diagnostic_probes,
                   "mean_heldout_frobenius": means, "recommend_scale": recommend_scale,
                   "gate_definition": "learned heldout error + preregistered margin < both random mean and Haar, mean half/temporal distance correlation >= .5; operational gate only",
                   "H1": "unit-test fixture only; no H1 inference or scaling authorization" if not eligible else "not established; operational gate passed" if recommend_scale else "not supported by operational gate; scaling not recommended",
                   "rows": rows, "stability": stability}
        write_json(run.path/"stage2_summary.json", summary)
        markdown = "# Stage 2\n\n"+summary["H1"]+"\n\n|Control|Mean heldout relative Frobenius error|\n|---|---:|\n"
        markdown += "".join(f"|{name}|{value:.8g}|\n" for name, value in means.items())
        markdown += "\nRandom trees: individual rows in JSON. Heads are correlated, not independent statistical replicates.\n"
        (run.path/"stage2_summary.md").write_text(markdown)
        run.finish(summary)
        return {"run_dir": str(run.path), "recommend_scale": summary["recommend_scale"]}
    except Exception as error:
        run.finish({"rows": rows}, error)
        raise
