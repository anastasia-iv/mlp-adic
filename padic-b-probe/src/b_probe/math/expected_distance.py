"""Independent digits and independent distinct objects; exact moments, no STE."""

import torch
from .finite_ring import Ring


def all_pairs(lengths, device=None):
    rows = [(b, i, j) for b, n in enumerate(lengths) for i in range(n) for j in range(i+1, n)]
    return torch.tensor(rows, dtype=torch.long, device=device).reshape(-1, 3)


def soft_prefix_loss(pi, pairs, target, rho=0.5):
    """pi [batch,words,L,p], pairs [N,3]=(batch,i,j); each pair is distinct.

    Returned loss is a mean over supplied unordered pairs, not all padded entries.
    Caller defines sampling and cross-sentence weighting. Production uses every pair
    within each sentence, then averages SENTENCE risks equally.
    """
    if pi.ndim != 4 or pairs.ndim != 2 or pairs.shape[1] != 3 or len(pairs) == 0:
        raise ValueError("invalid probability/pair shapes or empty pair set")
    Ring(pi.shape[-1],pi.shape[-2])
    if pairs.dtype != torch.long or not 0 < rho < 1:
        raise ValueError("invalid indices or rho")
    b, i, j = pairs.unbind(-1)
    if torch.any(i == j) or torch.any(pairs < 0) or torch.any(b >= pi.shape[0]) or torch.any(i >= pi.shape[1]) or torch.any(j >= pi.shape[1]):
        raise ValueError("pairs must address distinct valid words in one sentence")
    if target.shape != (len(pairs),) or not torch.isfinite(target).all():
        raise ValueError("target must have shape [N]")
    if not torch.isfinite(pi).all() or torch.any(pi < 0) or not torch.allclose(pi.sum(-1), torch.ones_like(pi[..., 0]), atol=1e-5, rtol=1e-5):
        raise ValueError("invalid categorical probabilities")
    match = (pi[b, i] * pi[b, j]).sum(-1)
    Q = torch.cat((torch.ones_like(match[:, :1]), match.cumprod(-1)), -1)
    mass = Q[:, :-1] - Q[:, 1:]
    scale = pi.new_tensor(rho).pow(torch.arange(pi.shape[-2], device=pi.device))
    mean = (mass * scale).sum(-1)
    second = (mass * scale.square()).sum(-1)
    pair_loss = second - 2*target*mean + target.square()
    return {"Q": Q, "mean": mean, "second": second, "collision": Q[:, -1],
            "pair_loss": pair_loss, "loss": pair_loss.mean()}


@torch.no_grad()
def hard_decode(pi):
    if pi.ndim < 2:
        raise ValueError("expected [...,L,p]")
    L, p = pi.shape[-2:]
    Ring(p,L)
    if not torch.isfinite(pi).all():
        raise ValueError('hard decoding requires finite logits/probabilities')
    if p**L > torch.iinfo(torch.int64).max:
        raise ValueError("address does not fit int64")
    powers = torch.tensor([p**k for k in range(L)], device=pi.device, dtype=torch.long)
    return (pi.argmax(-1) * powers).sum(-1)
