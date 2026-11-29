"""Finite van der Put expansions using exact p-adic balls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from padic_nn.arithmetic.ring import ModRing
from .mahler import floor_log_p


def digits_p(index: int, p: int) -> int:
    """Ball depth: one for 0,...,p-1, otherwise floor(log_p(m))+1."""
    if index < 0:
        raise ValueError("van der Put indices must be non-negative")
    return 1 if index == 0 else floor_log_p(index, p) + 1


def ball_indicator(index: int, value: int, p: int) -> int:
    depth = digits_p(index, p)
    return int((value - index) % (p**depth) == 0)


@dataclass(frozen=True)
class VanDerPutFunction:
    """Sparse compatible expansion parameterized by free b_m.

    B_0=b_0 and B_m=p**floor(log_p(m))*b_m for m>=1.  Terms whose
    scale is divisible by p**L vanish at precision L. This also makes a fixed
    sparse expansion into a consistent family across precisions.
    """

    coefficients: Mapping[int, int]

    def __post_init__(self):
        if any(isinstance(m, bool) or not isinstance(m, int) or m < 0 for m in self.coefficients):
            raise ValueError("expansion indices must be non-negative integers")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in self.coefficients.values()):
            raise TypeError("van der Put coefficients must be integers")

    def __call__(self, value: int, ring: ModRing) -> int:
        x = ring.normalize(value)
        result = 0
        for index, coefficient in self.coefficients.items():
            if not isinstance(index, int) or index < 0:
                raise ValueError("expansion indices must be non-negative integers")
            if index >= ring.modulus:
                continue  # The coefficient scale is zero in R_L.
            if ball_indicator(index, x, ring.p):
                scale = 1 if index == 0 else ring.p ** floor_log_p(index, ring.p)
                result = ring.add(result, scale * coefficient)
        return result

    def lut(self, ring: ModRing) -> list[int]:
        return [self(x, ring) for x in range(ring.modulus)]

    def prefix_evaluate(self, value: int, ring: ModRing) -> int:
        """Sparse-trie path: only the prefixes of x can activate a ball."""
        x = ring.normalize(value)
        result = self.coefficients.get(x % ring.p, 0)
        for depth in range(2, ring.precision + 1):
            index = x % ring.p**depth
            if index >= ring.p**(depth - 1):
                result += ring.p**(depth - 1) * self.coefficients.get(index, 0)
        return result % ring.modulus
