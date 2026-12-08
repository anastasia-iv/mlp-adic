import torch
from torch import nn

from b_probe.probes.linear_digit_probe import LinearDigitProbe


def poincare_distance(x, y):
    # Curvature -1: d=2 asinh(||x-y|| / sqrt((1-||x||²)(1-||y||²))).
    denominator = ((1-x.square().sum(-1))*(1-y.square().sum(-1))).clamp_min(1e-12).sqrt()
    return 2*torch.asinh(torch.linalg.vector_norm(x-y, dim=-1)/denominator)


def expmap0(v):
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    # Finite radius avoids float32 boundary singularities. Fixed, not test-tuned.
    radius = norm.clamp(max=5.)
    ratio = torch.where(norm > 1e-12,radius.tanh()/norm.clamp_min(1e-12),torch.ones_like(norm))
    return v*ratio


class MatchedMetricProbe(nn.Module):
    """Exactly the digit probe's d*r + r*(Lp) + Lp trainable parameters.

    Euclidean/Poincare adapted to the SAME cophenetic MSE target, not claimed
    reproductions of graph-path results. MLP has the same weights, a tanh only.
    """
    def __init__(self, input_dim, p, L, rank, kind):
        super().__init__()
        reference = LinearDigitProbe(input_dim, p, L, rank)
        self.encoder, self.head = reference.encoder, reference.head
        self.kind = kind
        if kind not in ('euclidean', 'poincare', 'mlp'):
            raise ValueError('unknown matched metric probe')

    def forward(self, h):
        z = self.encoder(h)
        if self.kind == 'mlp':
            z = z.tanh()
        z = self.head(z)
        return expmap0(z) if self.kind == 'poincare' else z

    def distances(self, z, i, j):
        if self.kind == 'poincare':
            return poincare_distance(z[i], z[j])
        return torch.linalg.vector_norm(z[i]-z[j], dim=-1)


class HewittManning(nn.Module):
    """Squared Euclidean graph-path distance; separate depth head/model."""
    def __init__(self, input_dim, rank):
        super().__init__()
        self.proj = nn.Parameter(torch.empty(input_dim, rank))
        nn.init.uniform_(self.proj, -.05, .05)

    def forward(self, h):
        return h @ self.proj

    def distances(self, z, i, j):
        return (z[i]-z[j]).square().sum(-1)

    def depths(self, z):
        return z.square().sum(-1)


def build_probe(config, input_dim):
    kind = config['probe']
    args = (input_dim, config['p'], config['L'], config['rank'])
    if kind in ('padic', 'ordinary_tree'):
        # Isometric address/tree representations MUST have identical capacity.
        return LinearDigitProbe(*args)
    if kind == 'hewitt_manning':
        return HewittManning(input_dim, config['rank'])
    return MatchedMetricProbe(*args, kind=kind)
