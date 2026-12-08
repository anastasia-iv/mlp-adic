"""Narrow adapters, never replacements for unavailable external optimizers."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import torch
from .ultra_adamw import UltrametricAdamW
from .ultra_sgd import UltrametricSGD


def external_module(cfg, label, module):
    if not cfg.baseline_repo:
        raise RuntimeError(f"{label}: baseline_repo must point to a separately installed audited checkout")
    root = Path(cfg.baseline_repo).resolve()
    audit = json.loads(Path(cfg.source_audit).read_text())["repositories"][label]
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"], text=True)
    dirty = "\n".join(line for line in dirty.splitlines() if not (line.startswith("?? ") and "/__pycache__/" in "/"+line[3:] and line.endswith(".pyc")))
    if actual != audit["commit"] or dirty:
        raise RuntimeError(f"{label}: require clean checkout at audited commit {audit['commit']}")
    if audit.get("license") in {None, "NOASSERTION"} and not cfg.baseline_options.get("license_reviewed", False):
        raise RuntimeError(f"{label}: license not machine-verified; review upstream terms and set license_reviewed explicitly")
    sys.path.insert(0, str(root))
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        loaded = importlib.import_module(module)
    finally:
        sys.dont_write_bytecode = previous
    if not Path(loaded.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f"{label}: imported wrong installation, expected audited checkout")
    return loaded


def make_optimizer(cfg, groups, model=None):
    common = dict(lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, **common, foreach=False, fused=False)
    if cfg.optimizer == "sgd":
        if cfg.weight_decay:
            raise ValueError("SGD controls require weight_decay=0: torch SGD decay is coupled, UltraSGD decay decoupled")
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum)
    if cfg.optimizer == "ultra_adamw":
        return UltrametricAdamW(groups, **common, match_rms=cfg.match_update_rms)
    if cfg.optimizer == "ultra_sgd":
        return UltrametricSGD(groups, **common, momentum=cfg.momentum, match_rms=cfg.match_update_rms)
    if cfg.optimizer in {"soap", "muon", "shampoo"} and cfg.mode != "dense_selected":
        raise ValueError("matrix baseline restricted to dense_selected; no implicit LoRA compatibility")
    if cfg.optimizer == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("installed torch has no Muon; no fallback")
        return torch.optim.Muon(groups, **common, **cfg.baseline_options)
    if cfg.optimizer == "soap":
        module = external_module(cfg, "SOAP", "soap")
        options = {k: v for k, v in cfg.baseline_options.items() if k != "license_reviewed"}
        return module.SOAP(groups, **common, **options)
    if cfg.optimizer == "shampoo":
        if sys.version_info < (3, 12):
            raise RuntimeError("audited Distributed Shampoo requires Python >=3.12")
        module = external_module(cfg, "Shampoo", "distributed_shampoo")
        options = {k: v for k, v in cfg.baseline_options.items() if k != "license_reviewed"}
        return module.DistributedShampoo(groups, **common, **options)
    if cfg.mode != "train_AB":
        raise ValueError("LoRA-RITE/PoLoRA require train_AB, not fixed_A or dense_selected")
    pairs = [(m.lora_A["default"].weight, m.lora_B["default"].weight)
             for m in model.modules() if hasattr(m, "lora_A")]
    if not pairs or any(not A.requires_grad or not B.requires_grad for A, B in pairs):
        raise ValueError("missing trainable LoRA A/B pairs")
    options = {k: v for k, v in cfg.baseline_options.items() if k != "license_reviewed"}
    if cfg.optimizer == "lora_rite":
        if cfg.clip_grad_norm:
            raise ValueError("disable external clipping for LoRA-RITE's internal clipping policy")
        module = external_module(cfg, "LoRA-RITE", "lora_rite")
        if "betas" not in options:
            raise ValueError("LoRA-RITE requires explicit baseline_options.betas (upstream has no default)")
        if options.get("relative_epsilon", False):
            raise ValueError("audited LoRA-RITE relative_epsilon path references undefined p_new upstream; forbidden")
        return module.LoRARite([p for pair in pairs for p in pair], **common, **options)
    if cfg.optimizer == "polora":
        module = external_module(cfg, "PoLoRA", "polora")
        if cfg.weight_decay:
            raise ValueError("audited PoLoRA API has no weight_decay; use explicit weight_decay=0 for all matched LoRA controls")
        from .external_state import serializable_polora
        return serializable_polora(module.Polora)(pairs=pairs, lr=cfg.lr, **options)
    raise ValueError("unsupported optimizer; never silently replace it")
