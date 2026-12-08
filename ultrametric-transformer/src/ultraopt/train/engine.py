from dataclasses import asdict
import math
from pathlib import Path
import time
import torch
from ..data.manifests import verify_cache, validate_cache_config
from ..data.packing import load_split, take_batch, loss_tokens, stream_indices
from ..models.loader import load_model
from ..optim.baseline_factory import make_optimizer
from ..utils.seed import seed_all
from ..utils.logging import Run, write_json, sha
from ..utils.checkpoints import save_checkpoint, load_checkpoint
from .evaluate import nll_sum, autocast, evaluate
from .callbacks import calibrate


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def schedule(cfg, tokens):
    if cfg.warmup_tokens and tokens < cfg.warmup_tokens:
        return max(1, tokens)/cfg.warmup_tokens
    fraction = (tokens-cfg.warmup_tokens)/max(1, cfg.token_budget-cfg.warmup_tokens)
    return .5*(1+math.cos(math.pi*min(1., max(0., fraction))))


def check_gate(cfg, device=None):
    if cfg.stage == "confirm" or cfg.token_budget >= 10_000_000:
        import json
        from ..utils.logging import fingerprint
        if not cfg.environment_gate:
            raise ValueError("confirmation/10M+ requires verified 100-step Stage-0 regression on this device")
        environment_gate = json.loads(Path(cfg.environment_gate).read_text())
        if environment_gate.get("passed") is not True or environment_gate.get("math_checks_passed") is not True or environment_gate.get("model_id") != cfg.model_id or environment_gate.get("source_sha") != fingerprint():
            raise ValueError("Stage-0 certificate absent, failed or belongs to another model/source")
        if any(environment_gate.get(k) != getattr(cfg, k) for k in ("model_revision", "mode", "layers", "projections")) or environment_gate.get("data_sha") != sha(Path(cfg.data_dir)/"manifest.json"):
            raise ValueError("Stage-0 certificate model/parameterization/cache mismatch")
        if device is not None:
            from ..utils.environment import environment
            current = environment(device)
            previous = environment_gate["environment"]
            if any(previous.get(k) != current.get(k) for k in ("python", "packages", "cuda_build", "gpu")):
                raise ValueError("Stage-0 GPU/software environment changed; repeat regression")
        if not cfg.structure_gate:
            raise ValueError("confirmation/10M+ requires an actual Stage-2 gate report")
        gate = json.loads(Path(cfg.structure_gate).read_text())
        if gate.get("recommend_scale") is not True or gate.get("benchmark_eligible") is not True or gate.get("checkpoint_count", 0) < 2:
            raise ValueError("Stage 2 does not recommend scaling; keep negative result")
        if gate.get("model_id") != cfg.model_id or gate.get("data_sha") != sha(Path(cfg.data_dir)/"manifest.json") or gate.get("source_sha") != fingerprint():
            raise ValueError("structural gate belongs to another model/cache")


def train(cfg, device="cpu", resume=None, stop_after_steps=None, root="runs", components=None):
    """Single-device true LM training. Components injection is for CPU regression only."""
    setup_started = time.perf_counter()
    cfg.validate()
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 0):
        raise ValueError("stop_after_steps must be a nonnegative absolute optimizer step")
    check_gate(cfg, device)
    if resume and cfg.optimizer == "lora_rite":
        raise ValueError("resume for this external adapter is not regression-validated; no silent claim of equivalent continuation")
    manifest = verify_cache(cfg.data_dir)
    validate_cache_config(manifest, cfg)
    seed_all(cfg.seed)
    model, groups, blocks = components if components is not None else load_model(cfg, device)
    model.to(device)
    optimizer = make_optimizer(cfg, groups, model)
    data_sha = sha(Path(cfg.data_dir)/"manifest.json")
    data = {name: load_split(cfg.data_dir, name) for name in ("train", "calibration", "validation", "test")}
    if cfg.calibration_examples > len(data["calibration"]["input_ids"]):
        raise ValueError("insufficient calibration examples")
    progress = dict(step=0, tokens=0, cursor=0, elapsed=0., input_tokens=0, calibration_seconds=0., optimizer_seconds=0., calibration_input_tokens=0, evaluation_input_tokens=0)
    if resume:
        progress = load_checkpoint(resume, model, optimizer, cfg, data_sha)
        if progress["tokens"] >= cfg.token_budget or (cfg.wall_budget_seconds is not None and progress["elapsed"] >= cfg.wall_budget_seconds):
            raise ValueError("checkpoint already completed its budget; refusing a duplicate no-op result")
        if stop_after_steps is not None and stop_after_steps <= progress["step"]:
            raise ValueError("absolute stop must be after the resumed checkpoint step")
    run = Run(cfg, device, root)
    run.manifest.update(data_sha=data_sha, benchmark_eligible=components is None,
                        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if resume:
        run.manifest["parent_checkpoint"] = str(Path(resume).resolve())
        run.manifest["parent_run"] = Path(resume).resolve().parent.name
        run.manifest["parent_checkpoint_name"] = Path(resume).name
        run.manifest["resume_step"] = progress["step"]
        run.manifest["resume_tokens"] = progress["tokens"]
        run.manifest["parent_checkpoint_sha256"] = sha(resume)
    write_json(run.path/"manifest.json", run.manifest)
    started, previous_elapsed = time.perf_counter(), progress["elapsed"]
    setup_seconds = started-setup_started
    params = [g["params"][0] for g in groups]
    permutations = {}
    try:
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if progress["step"] == 0 and 0 in cfg.diagnostic_checkpoints:
            save_checkpoint(run.path/"checkpoint-0.pt", model, optimizer, cfg, progress.copy(), run.manifest["data_sha"])
        while progress["tokens"] < cfg.token_budget:
            if stop_after_steps is not None and progress["step"] >= stop_after_steps:
                break
            progress["elapsed"] = previous_elapsed+time.perf_counter()-started
            if cfg.wall_budget_seconds is not None and progress["elapsed"] >= cfg.wall_budget_seconds:
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if cfg.optimizer.startswith("ultra_") and progress["step"] % cfg.calibration_interval == 0:
                report = calibrate(model, groups, blocks, optimizer, data["calibration"], cfg, device)
                progress["calibration_seconds"] += report["seconds"]
                progress["calibration_input_tokens"] += report["padded_input_tokens"]
                run.log({"event": "calibration", "step": progress["step"], "tokens": progress["tokens"], **report})
            batches, tokens, input_tokens = [], 0, 0
            remaining = cfg.token_budget-progress["tokens"]
            for _ in range(cfg.accumulation):
                count = len(data["train"]["input_ids"])
                indices = stream_indices(progress["cursor"], cfg.batch_size, count, cfg.seed, permutations)
                progress["cursor"] += cfg.batch_size
                batch = take_batch(data["train"], indices, device, remaining-tokens)
                tokens += loss_tokens(batch)
                input_tokens += batch["input_ids"].numel()
                batches.append(batch)
                if tokens >= remaining:
                    break
            if not tokens:
                raise ValueError("training microbatches have no non-padding next-token targets")
            total_loss = 0.
            for batch in batches:
                with autocast(device, cfg.precision):
                    loss = nll_sum(model, batch)
                total_loss += float(loss.detach())
                (loss/tokens).backward()  # weighted by tokens over the WHOLE accumulated step
            if not math.isfinite(total_loss):
                raise FloatingPointError("nonfinite training loss")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad_norm or float("inf"), error_if_nonfinite=True))
            lr = cfg.lr*schedule(cfg, progress["tokens"]+tokens)
            for group in optimizer.param_groups:
                group["lr"] = lr
            before = [p.detach().clone() for p in params]
            gradients = [p.grad.detach().clone() for p in params]
            sync(device)
            step_start = time.perf_counter()
            optimizer.step()
            sync(device)
            progress["optimizer_seconds"] += time.perf_counter()-step_start
            update_stats = []
            for group, old, gradient in zip(groups, before, gradients):
                p = group["params"][0]
                if not bool(torch.isfinite(p).all()):
                    raise FloatingPointError("nonfinite parameters after optimizer step")
                delta = p.detach()-old
                denominator = float(delta.norm()*gradient.norm())
                update_stats.append({"parameter": group["name"], "rms": float(delta.float().square().mean().sqrt()),
                                     "norm": float(delta.norm()), "gradient_update_cosine": float((delta*gradient).sum())/denominator if denominator else 0.})
            progress["step"] += 1
            progress["tokens"] += tokens
            progress["input_tokens"] += input_tokens
            progress["elapsed"] = previous_elapsed+time.perf_counter()-started
            event = {"event": "train", **progress, "lr": lr, "train_nll": total_loss/tokens,
                     "grad_norm_before_clip": grad_norm, "updates": update_stats,
                     "training_loss_tokens_per_second_including_overhead": progress["tokens"]/max(progress["elapsed"], 1e-12),
                     "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0}
            if progress["step"] % cfg.eval_interval == 0 or progress["tokens"] == cfg.token_budget:
                event["validation"] = evaluate(model, data["validation"], device, cfg.precision, cfg.batch_size)
                progress["evaluation_input_tokens"] += event["validation"]["padded_input_tokens"]
                sync(device)
                progress["elapsed"] = previous_elapsed+time.perf_counter()-started
                event["elapsed"] = progress["elapsed"]
                event["validation"]["perplexity"] = math.exp(min(event["validation"]["nll"], 700))
                if cfg.target_nll is not None and event["validation"]["nll"] <= cfg.target_nll and "time_to_target_seconds" not in progress:
                    progress["time_to_target_seconds"] = progress["elapsed"]
                    progress["tokens_to_target"] = progress["tokens"]
            run.log(event)
            if progress["step"] % cfg.checkpoint_interval == 0 or progress["step"] in cfg.diagnostic_checkpoints:
                save_checkpoint(run.path/f"checkpoint-{progress['step']}.pt", model, optimizer, cfg, progress.copy(), run.manifest["data_sha"])
        token_completed = progress["tokens"] == cfg.token_budget
        wall_completed = cfg.wall_budget_seconds is not None and progress["elapsed"] >= cfg.wall_budget_seconds
        completed = token_completed or wall_completed
        result = {**progress, "benchmark_eligible": components is None, "budget_completed": completed, "token_budget_completed": token_completed,
                  "termination": "token_budget" if token_completed else "wall_budget" if wall_completed else "interrupted",
                  "run_dir": str(run.path), "flops": None,
                  "setup_seconds_this_process": setup_seconds,
                  "wall_scope": "after model/cache/optimizer setup; includes calibration, evaluation, in-loop checkpoints and final checkpoint, excludes final checksum/report generation",
                  "flop_proxy": "6 * model_parameter_count * (training_input_tokens + calibration_input_tokens), approximate dense forward/backward proxy; excludes attention-quadratic, optimizer and evaluation",
                  "flop_proxy_value": 6*sum(p.numel() for p in model.parameters())*(progress["input_tokens"]+progress["calibration_input_tokens"])}
        if completed:
            result["validation"] = evaluate(model, data["validation"], device, cfg.precision, cfg.batch_size)
            result["test"] = evaluate(model, data["test"], device, cfg.precision, cfg.batch_size)
            for name in ("validation", "test"):
                result[name]["perplexity"] = math.exp(min(result[name]["nll"], 700))
            progress["evaluation_input_tokens"] += result["validation"]["padded_input_tokens"]+result["test"]["padded_input_tokens"]
        sync(device)
        progress["elapsed"] = previous_elapsed+time.perf_counter()-started
        result.update(progress)
        save_checkpoint(run.path/"last.pt", model, optimizer, cfg, progress.copy(), run.manifest["data_sha"])
        result["elapsed"] = previous_elapsed+time.perf_counter()-started
        result["wall_budget_overshoot_seconds"] = max(0., result["elapsed"]-cfg.wall_budget_seconds) if cfg.wall_budget_seconds is not None else None
        if completed:
            run.log({"event": "final", "step": progress["step"], "tokens": progress["tokens"],
                     "elapsed": result["elapsed"], "validation": result["validation"], "test": result["test"],
                     "termination": result["termination"]})
        run.finish(result, status="completed" if completed else "interrupted")
        return result
    except Exception as error:
        run.finish(progress, error)
        raise
