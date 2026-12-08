from contextlib import nullcontext
import math
import torch
import torch.nn.functional as F
from ..data.packing import loss_tokens, take_batch


def autocast(device, precision):
    if precision == "bf16" and torch.device(device).type != "cuda":
        raise ValueError("this BF16 experiment requires CUDA; explicitly choose precision=fp32 for CPU")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if torch.device(device).type == "cuda" and precision == "bf16" else nullcontext()


def nll_sum(model, batch):
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           batch["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum")


@torch.no_grad()
def evaluate(model, data, device, precision, batch_size=1):
    training = model.training
    model.eval()
    total, tokens = 0., 0
    try:
        for start in range(0, len(data["input_ids"]), batch_size):
            batch = take_batch(data, list(range(start, min(start+batch_size, len(data["input_ids"])))), device)
            count = loss_tokens(batch)
            with autocast(device, precision):
                total += float(nll_sum(model, batch))
            tokens += count
    finally:
        model.train(training)
    if not tokens or not math.isfinite(total):
        raise ValueError("empty/nonfinite evaluation")
    return {"nll": total/tokens, "loss_tokens": tokens, "padded_input_tokens": data["input_ids"].numel()}
