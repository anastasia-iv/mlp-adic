"""Ordinary local product quantization baseline; NO progressive decoder bound.

Each bitrate needs its own fitted artifact. Truncating a binary index is not a
lower-rate PQ codebook. Actual full codebook costs must be included in budgets.
"""

import torch
from .codecs import BaseCodec
from .math import Ring, positive_int


class ProductQuantizer(BaseCodec):
    progressive = False

    def __init__(self, p, L, m, d):
        super().__init__()
        self.ring, self.m, self.d = Ring(p, L), m, d
        if not positive_int(m) or not positive_int(d) or d % m or self.ring.q > 4096:
            raise ValueError("local PQ needs m|d and p**L<=4096")
        self.words = torch.nn.Parameter(torch.randn(m, self.ring.q, d // m) * 0.05)

    @torch.no_grad()
    def encode(self, x, **kwargs):
        if x.shape[-1] != self.d or not torch.isfinite(x).all():
            raise ValueError("invalid PQ input")
        chunks = x.reshape(*x.shape[:-1], self.m, self.d // self.m)
        return (chunks.unsqueeze(-2) - self.words).square().sum(-1).argmin(-1)

    def decode(self, z, k):
        self.ring.check(z)
        if k != self.ring.L or z.shape[-1] != self.m:
            raise ValueError(
                "PQ has no shared lower-precision decoder; fit a separate bitrate"
            )
        chunks = [self.words[c][z[..., c]] for c in range(self.m)]
        return torch.cat(chunks, -1)
