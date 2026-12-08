"""Fixed-query attention reference and the LOCAL (not network/PPL) bound."""

import math
import torch


def attention(q, K, V, allowed=None):
    if q.ndim < 2 or K.ndim < 2 or V.ndim < 2 or q.shape[-1] < 1 or K.shape[-2] < 1:
        raise ValueError("nonempty attention dimensions required")
    if (
        q.shape[-1] != K.shape[-1]
        or K.shape[:-1] != V.shape[:-1]
        or q.shape[:-2] != K.shape[:-2]
    ):
        raise ValueError("expected q [...,Q,d], K [...,T,d], V [...,T,dv]")
    if not all(torch.isfinite(t).all() for t in (q, K, V)):
        raise ValueError("finite tensors required")
    if allowed is not None and allowed.dtype != torch.bool:
        raise ValueError("allowed mask must be bool")
    logits = q @ K.transpose(-1, -2) / math.sqrt(q.shape[-1])
    valid = (
        torch.ones_like(logits, dtype=torch.bool)
        if allowed is None
        else torch.broadcast_to(allowed, logits.shape)
    )
    if not torch.isfinite(logits.masked_select(valid)).all():
        raise ValueError(
            "attention logits overflow; use a wider dtype or smaller magnitudes"
        )
    if allowed is not None:
        if allowed.dtype != torch.bool:
            raise ValueError("allowed mask must be bool")
        if not torch.broadcast_to(allowed, logits.shape).any(-1).all():
            raise ValueError("all-masked query has undefined attention")
        logits = logits.masked_fill(~allowed, -torch.inf)
    weights = logits.softmax(-1)
    output = weights @ V
    if not torch.isfinite(output).all() or not torch.isfinite(weights).all():
        raise ValueError("nonfinite attention output/weights")
    return output, weights


def attention_bound(q, K, V, Khat, Vhat, allowed=None):
    if (
        q.ndim < 2
        or K.ndim < 2
        or V.ndim < 2
        or q.shape[-1] < 1
        or K.shape[-2] < 1
        or q.shape[-1] != K.shape[-1]
        or K.shape[:-1] != V.shape[:-1]
        or q.shape[:-2] != K.shape[:-2]
    ):
        raise ValueError("incompatible attention dimensions")
    if K.shape != Khat.shape or V.shape != Vhat.shape:
        raise ValueError("reconstruction shape mismatch")
    if not all(torch.isfinite(t).all() for t in (q, K, V, Khat, Vhat)):
        raise ValueError("finite tensors required")
    if allowed is not None and allowed.dtype != torch.bool:
        raise ValueError("allowed mask must be bool")
    # Broadcast errors over each query. Disallowed/future tokens contribute zero
    # even if their KV reconstruction is wildly inaccurate.
    shape = (*q.shape[:-2], q.shape[-2], K.shape[-2])
    mask = (
        torch.ones(shape, dtype=torch.bool, device=q.device)
        if allowed is None
        else torch.broadcast_to(allowed, shape)
    )
    if not mask.any(-1).all():
        raise ValueError("no valid past tokens")
    ek = (
        torch.linalg.vector_norm(K - Khat, dim=-1)
        .unsqueeze(-2)
        .expand(shape)
        .masked_fill(~mask, 0.0)
        .amax(-1)
    )
    ev = (
        torch.linalg.vector_norm(V - Vhat, dim=-1)
        .unsqueeze(-2)
        .expand(shape)
        .masked_fill(~mask, 0.0)
        .amax(-1)
    )
    vmax = (
        torch.linalg.vector_norm(V, dim=-1)
        .unsqueeze(-2)
        .expand(shape)
        .masked_fill(~mask, 0.0)
        .amax(-1)
    )
    qnorm = torch.linalg.vector_norm(q, dim=-1)
    return {
        "output_bound": ev + 2 * vmax * qnorm * ek / math.sqrt(q.shape[-1]),
        "weights_l1_bound": 2 * qnorm * ek / math.sqrt(q.shape[-1]),
        "eps_K": ek,
        "eps_V": ev,
        "Vmax": vmax,
    }
