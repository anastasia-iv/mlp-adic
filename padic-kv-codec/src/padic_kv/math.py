from dataclasses import dataclass
from math import isfinite, isqrt
import torch


def positive_int(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 1


@dataclass(frozen=True)
class Ring:
    p: int
    L: int

    def __post_init__(self):
        if (
            not positive_int(self.p)
            or self.p < 2
            or any(self.p % d == 0 for d in range(2, isqrt(self.p) + 1))
        ):
            raise ValueError("p must be prime")
        if not positive_int(self.L):
            raise ValueError("L must be a positive integer")
        if self.q > 2**63 - 1:
            raise ValueError("Torch integer codes require p**L <= INT64_MAX")

    @property
    def q(self):
        return self.p**self.L

    def level(self, k):
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= self.L:
            raise ValueError("k must be an integer in [0,L]")
        return k

    def check(self, z):
        if z.dtype != torch.long or z.ndim < 1 or z.shape[-1] < 1:
            raise ValueError("codes must be int64 [...,m] with m>=1")
        if torch.any(z < 0) or torch.any(z >= self.q):
            raise ValueError("noncanonical code")

    def project(self, z, k):
        self.level(k)
        self.check(z)
        return z % self.p**k

    def digits(self, z):
        self.check(z)
        return torch.stack([(z // self.p**j) % self.p for j in range(self.L)], -2)

    def from_digits(self, a):
        if (
            a.dtype != torch.long
            or a.ndim < 2
            or a.shape[-2] != self.L
            or torch.any(a < 0)
            or torch.any(a >= self.p)
        ):
            raise ValueError("digits must have shape [...,L,m] in [0,p)")
        return sum(a[..., j, :] * self.p**j for j in range(self.L))

    def common_depth(self, a, b):
        self.check(a)
        self.check(b)
        if a.shape != b.shape:
            raise ValueError("shape mismatch")
        result = torch.zeros(a.shape[:-1], dtype=torch.long, device=a.device)
        for k in range(1, self.L + 1):
            result += ((a - b) % self.p**k == 0).all(-1)
        return result

    def distance(self, a, b):
        depth = self.common_depth(a, b)
        value = torch.tensor(float(self.p), device=a.device, dtype=torch.float64).pow(
            -depth
        )
        return torch.where(depth == self.L, 0.0, value)


def check_bound(C, rho, L, k):
    if (
        not isfinite(C)
        or C < 0
        or not isfinite(rho)
        or not 0 < rho < 1
        or not positive_int(L)
    ):
        raise ValueError("C>=0, finite 0<rho<1, L>=1 required")
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= L:
        raise ValueError("invalid level")


def tail_bound(C, rho, L, k):
    check_bound(C, rho, L, k)
    # Finite sum is stable also near rho=1 and exactly zero at k=L.
    return C * sum(rho**j for j in range(k, L))


def pair_bound(C, rho, L, k):
    return 2 * tail_bound(C, rho, L, k)
