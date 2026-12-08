from dataclasses import dataclass, field
from typing import get_type_hints, get_origin, get_args
import types
import math
import json
from pathlib import Path
import re
import yaml


@dataclass
class Config:
    model_id: str = "Qwen/Qwen2.5-0.5B"
    model_revision: str = ""
    data_revision: str = ""
    data_dir: str = "data_cache/qwen05"
    stage: str = "pilot"
    mode: str = "dense_selected"
    layers: list[int] = field(default_factory=lambda: [0, 6, 12, 18, 23])
    projections: list[str] = field(default_factory=lambda: ["q_proj"])
    rank: int = 16
    lora_alpha: int = 32
    p: int = 2
    tree: str = "natural_rope"
    tree_seed: int = 0
    random_tree_seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    operator: str = "hierarchical"
    alpha: float = .5
    rho: float = .1
    beta: float = .5
    optimizer: str = "adamw"
    lr: float = .0001
    weight_decay: float = .01
    momentum: float = 0.
    match_update_rms: bool = False
    seed: int = 71
    confirm_seeds: list[int] = field(default_factory=lambda: [71, 72, 73])
    sequence_length: int = 1024
    batch_size: int = 1
    accumulation: int = 4
    token_budget: int = 2097152
    wall_budget_seconds: float | None = None
    warmup_tokens: int = 131072
    precision: str = "bf16"
    gradient_checkpointing: bool = True
    clip_grad_norm: float = 1.
    calibration_examples: int = 16
    calibration_interval: int = 100
    eval_interval: int = 25
    checkpoint_interval: int = 100
    diagnostic_checkpoints: list[int] = field(default_factory=lambda: [0, 100, 200])
    probe_seed: int = 101
    diagnostic_probes: int = 16
    target_nll: float | None = None
    structure_gate: str | None = None
    environment_gate: str | None = None
    structure_margin: float = .01
    pilot_lr_candidates: list[float] = field(default_factory=lambda: [3e-5, 1e-4, 3e-4])
    pilot_lr_by_optimizer: dict = field(default_factory=lambda: {
        "sgd": [.01, .1, 1.], "ultra_sgd": [.01, .1, 1.],
        "muon": [.001, .01, .1], "soap": [.0003, .003, .03], "shampoo": [.001, .01, .1]})
    baseline_repo: str | None = None
    baseline_options: dict = field(default_factory=dict)
    source_audit: str = "reports/source_audit.json"

    def validate(self):
        def matches(value, hint):
            origin = get_origin(hint)
            if origin is types.UnionType:
                return any(matches(value, t) for t in get_args(hint))
            if origin is list:
                return type(value) is list and all(matches(v, get_args(hint)[0]) for v in value)
            if hint is float:
                return type(value) in (float, int) and math.isfinite(value)
            return type(value) is hint
        for key, hint in get_type_hints(type(self)).items():
            if not matches(getattr(self, key), hint):
                raise TypeError(f"{key}: expected {hint}, got {type(getattr(self, key)).__name__}")
        if self.model_id not in {"Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"}:
            raise ValueError("this protocol uses the two audited Qwen Base models, not Instruct")
        for key in ("sequence_length", "batch_size", "accumulation", "token_budget", "calibration_examples", "calibration_interval", "eval_interval", "checkpoint_interval", "rank", "lora_alpha", "diagnostic_probes"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.sequence_length < 2 or self.calibration_examples < 4 or self.calibration_examples % 2:
            raise ValueError("need length>=2 and even calibration N>=4 for disjoint halves")
        if self.mode not in {"dense_selected", "fixed_A", "train_AB"} or self.precision not in {"fp32", "bf16"}:
            raise ValueError("invalid parameterization/precision")
        if self.optimizer not in {"sgd", "adamw", "ultra_sgd", "ultra_adamw", "muon", "soap", "shampoo", "lora_rite", "polora"}:
            raise ValueError("unknown optimizer; silent fallback forbidden")
        if not 0 <= self.beta <= 1 or self.rho <= 0 or self.alpha not in (.5, 1.) or self.lr <= 0:
            raise ValueError("invalid gain/lr options")
        if self.weight_decay < 0 or self.clip_grad_norm < 0 or not 0 <= self.momentum < 1:
            raise ValueError("invalid decay/clipping/momentum")
        if len(set(self.random_tree_seeds)) < 5:
            raise ValueError("at least five independent random trees required")
        if self.tree not in {"natural_rope", "balanced_gradient_tree", "random_tree", "contiguous_haar_tree", "identity", "diagonal", "diagonal_budget", "head_block", "full"}:
            raise ValueError("unknown tree")
        if self.operator not in {"hierarchical", "identity", "diagonal", "diagonal_budget", "head_block", "full"}:
            raise ValueError("unknown operator")
        if self.tree in {"identity", "diagonal", "diagonal_budget", "head_block", "full"}:
            if self.operator not in {"hierarchical", self.tree}:
                raise ValueError("conflicting control tree and operator")
            self.operator = self.tree
        if self.operator == "full" and self.stage != "diagnostic":
            raise ValueError("full row inverse is diagnostic only, not a cheap pilot control")
        if self.stage not in {"diagnostic", "pilot", "confirm", "exploratory", "regression"}:
            raise ValueError("unknown stage")
        if not self.layers or len(set(self.layers)) != len(self.layers) or min(self.layers) < 0 or not self.projections or len(set(self.projections)) != len(self.projections) or not set(self.projections) <= {"q_proj", "k_proj"}:
            raise ValueError("explicit distinct q/k projections and layers required")
        if self.warmup_tokens < 0 or self.warmup_tokens >= self.token_budget:
            raise ValueError("warmup must be shorter than total budget")
        if self.wall_budget_seconds is not None and self.wall_budget_seconds <= 0:
            raise ValueError("wall budget must be positive; it is a wall-clock, not exact FLOP budget")
        if self.structure_margin < 0:
            raise ValueError("structural advantage margin cannot be negative")
        if self.match_update_rms and self.optimizer not in {"sgd", "adamw", "ultra_sgd", "ultra_adamw"}:
            raise ValueError("RMS-preserving ablation only implemented for Ultra versus its ordinary SGD/AdamW reference")
        if self.baseline_options and self.optimizer in {"sgd", "adamw", "ultra_sgd", "ultra_adamw"}:
            raise ValueError("baseline_options are external-optimizer options, not ignored native hyperparameters")
        if self.diagnostic_checkpoints != sorted(set(self.diagnostic_checkpoints)) or not self.diagnostic_checkpoints or self.diagnostic_checkpoints[0] != 0:
            raise ValueError("distinct sorted diagnostic checkpoints must include initialization")
        if len(set(self.confirm_seeds)) < 3 or not self.pilot_lr_candidates or min(self.pilot_lr_candidates) <= 0:
            raise ValueError("three confirmation seeds and positive LR search candidates required")
        for optimizer, candidates in self.pilot_lr_by_optimizer.items():
            if optimizer not in {"sgd", "ultra_sgd", "adamw", "ultra_adamw", "muon", "soap", "shampoo", "polora", "lora_rite"} or type(candidates) is not list or len(candidates) != len(self.pilot_lr_candidates) or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in candidates):
                raise ValueError("optimizer LR ranges must be positive and have equal trial counts")
        if self.stage == "confirm" and self.seed not in self.confirm_seeds:
            raise ValueError("confirmation seed must be in preregistered seed list")
        for ref in (self.model_revision, self.data_revision):
            if not re.fullmatch(r"[0-9a-f]{40}", ref):
                raise ValueError("immutable model/data SHA required; resolve via source_audit")
        return self


def load_config(path, overrides=None):
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("YAML mapping required")
    raw.update({k: v for k, v in (overrides or {}).items() if v is not None})
    cfg = Config(**raw)  # unknown keys intentionally fail
    audit = json.loads(Path(cfg.source_audit).read_text())
    if not cfg.model_revision:
        cfg.model_revision = audit["hf"][cfg.model_id]["revision"]
    if not cfg.data_revision:
        cfg.data_revision = audit["hf"]["HuggingFaceFW/fineweb-edu"]["revision"]
    return cfg.validate()
