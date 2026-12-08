import torch
from torch import nn
from b_probe.math.finite_ring import Ring


class LinearDigitProbe(nn.Module):
    def __init__(self, input_dim, p, L, rank=16):
        super().__init__()
        self.ring = Ring(p, L)
        if rank < 1 or input_dim < 1:
            raise ValueError('positive dimension/rank required')
        if self.ring.q > torch.iinfo(torch.int64).max:
            raise ValueError('hard addresses must fit int64')
        self.encoder = nn.Linear(input_dim, rank, bias=False)
        self.head = nn.Linear(rank, L*p, bias=True)

    def logits(self, h):
        return self.head(self.encoder(h)).reshape(*h.shape[:-1], self.ring.L, self.ring.p)

    def forward(self, h, temperature=1.):
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        return (self.logits(h)/temperature).softmax(-1)
