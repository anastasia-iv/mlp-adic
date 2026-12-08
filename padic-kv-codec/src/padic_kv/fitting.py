"""Hard alternating assignment/codebook optimization, train-only calibration."""

import copy
import torch
from .codecs import NestedScalar
from .uniform import UniformPerToken


def fit_codec(
    codec,
    train,
    validation,
    *,
    steps=100,
    batch_size=128,
    lr=0.01,
    seed=0,
    split="train",
    state=None,
    stop_after=None,
    checkpoint_callback=None,
    objective="multilevel",
):
    if (
        split != "train"
        or train.ndim != 2
        or len(train) == 0
        or validation.ndim != 2
        or len(validation) == 0
    ):
        raise ValueError(
            "nonempty disjoint train/validation tensors required; test is not a fitting split"
        )
    if (
        train.shape[-1] != codec.d
        or validation.shape[-1] != codec.d
        or not torch.isfinite(train).all()
        or not torch.isfinite(validation).all()
    ):
        raise ValueError("invalid fitting data")
    if isinstance(codec, NestedScalar):
        codec.fit(train, split)
        return {"steps": 0, "history": [], "state": None}
    if isinstance(codec, UniformPerToken):
        return {"steps": 0, "history": [], "state": None}
    if steps < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("positive fitting budget required")
    if objective not in ("multilevel", "full"):
        raise ValueError("objective must be multilevel/full")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.Adam(codec.parameters(), lr=lr)
    start, best, best_state, history = 0, float("inf"), None, []
    identity = {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "shape": list(train.shape),
        "objective": objective,
    }
    if state is not None:
        if state["identity"] != identity:
            raise ValueError("resume optimizer/budget identity changed")
        codec.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["rng"].cpu())
        start, best, best_state, history = (
            state["step"],
            state["best"],
            state["best_model"],
            state["history"],
        )
    limit = min(steps, stop_after) if stop_after is not None else steps
    for step in range(start, limit):
        index = torch.randint(
            len(train), (min(batch_size, len(train)),), generator=generator
        ).to(train.device)
        x = train[index]
        z = codec.encode(x)
        optimizer.zero_grad(set_to_none=True)
        levels = (
            range(1, codec.ring.L + 1)
            if objective == "multilevel" and getattr(codec, "progressive", True)
            else [codec.ring.L]
        )
        loss = sum((codec.decode(z, k) - x).square().mean() for k in levels) / len(
            levels
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            codec.parameters(), 10.0, error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            score = float(
                (codec.decode(codec.encode(validation), codec.ring.L) - validation)
                .square()
                .mean()
            )
        if score < best:
            best, best_state = score, copy.deepcopy(codec.state_dict())
        history.append(
            {
                "step": step + 1,
                "train_multilevel_mse": float(loss.detach()),
                "validation_full_mse": score,
            }
        )
        if checkpoint_callback is not None:
            checkpoint_callback(
                {
                    "identity": identity,
                    "model": copy.deepcopy(codec.state_dict()),
                    "optimizer": copy.deepcopy(optimizer.state_dict()),
                    "rng": generator.get_state(),
                    "step": step + 1,
                    "best": best,
                    "best_model": best_state,
                    "history": list(history),
                }
            )
    checkpoint = {
        "identity": identity,
        "model": copy.deepcopy(codec.state_dict()),
        "optimizer": optimizer.state_dict(),
        "rng": generator.get_state(),
        "step": limit,
        "best": best,
        "best_model": best_state,
        "history": history,
    }
    # Keep LAST for resume; caller's inference object is the validation-selected BEST.
    if best_state is not None:
        codec.load_state_dict(best_state)
    return {"steps": limit, "history": history, "state": checkpoint}
