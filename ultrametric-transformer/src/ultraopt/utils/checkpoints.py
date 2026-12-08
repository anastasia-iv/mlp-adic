"""Checkpoints are trusted local pickle artifacts, never downloaded executable inputs."""
from dataclasses import asdict
import os
from pathlib import Path
import random
import numpy as np
import torch
from .logging import fingerprint


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def save_checkpoint(path, model, optimizer, cfg, progress, data_sha):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": asdict(cfg), "source_sha": fingerprint(), "data_sha": data_sha,
               "resume_supported": cfg.optimizer != "lora_rite",
               "trainable": {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad},
               "optimizer": optimizer.state_dict(), "progress": progress, "rng": rng_state()}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path, expected_config, data_sha, source_sha=None, step=None):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    if saved["config"] != expected_config or saved["data_sha"] != data_sha or saved["source_sha"] != (source_sha or fingerprint()):
        raise ValueError("checkpoint requires identical resolved config, data and source code")
    if step is not None and saved["progress"]["step"] != step:
        raise ValueError("checkpoint optimizer step does not match requested checkpoint")
    return saved


def restore_trainable(saved, model):
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != saved["trainable"].keys():
        raise ValueError("checkpoint parameterization mismatch")
    for name, parameter in trainable.items():
        tensor = saved["trainable"][name]
        if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype or not bool(torch.isfinite(tensor).all()):
            raise ValueError("checkpoint trainable tensor shape/dtype/finite mismatch")
    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(saved["trainable"][name])


def load_checkpoint(path, model, optimizer, cfg, data_sha):
    saved = read_checkpoint(path, asdict(cfg), data_sha)
    if not saved.get("resume_supported", False):
        raise ValueError("external optimizer checkpoint is inference/diagnostic only; continuation is unvalidated")
    restore_trainable(saved, model)
    optimizer.load_state_dict(saved["optimizer"])
    random.setstate(saved["rng"]["python"])
    np.random.set_state(saved["rng"]["numpy"])
    torch.set_rng_state(saved["rng"]["torch"])
    if saved["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
    return saved["progress"]
