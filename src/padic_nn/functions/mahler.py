"""Finite compatible Mahler expansions evaluated with integer binomials."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Sequence

from padic_nn.arithmetic.ring import ModRing


def floor_log_p(n: int, p: int) -> int:
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("log index must be positive")
    if not isinstance(p, int) or isinstance(p, bool) or p < 2:
        raise ValueError("base must be an integer at least two")
    power = 0
    while n >= p:
        n //= p
        power += 1
    return power


@dataclass(frozen=True)
class MahlerFunction:
    """A 1-Lipschitz Mahler expansion with free coefficients c_n.

    f(x) = c_0 + sum_{n>=1} p**floor(log_p(n)) c_n binom(x,n).
    ``math.comb`` performs the division in Z before reduction; no inverse of
    n! is attempted in R_L.
    """

    coefficients: Sequence[int]

    def __post_init__(self):
        if any(isinstance(x, bool) or not isinstance(x, int) for x in self.coefficients):
            raise TypeError("Mahler coefficients must be integers")

    def __call__(self, value: int, ring: ModRing) -> int:
        if not self.coefficients:
            return 0
        x = ring.normalize(value)
        result = ring.normalize(self.coefficients[0])
        for n, coefficient in enumerate(self.coefficients[1:], start=1):
            scale = ring.p ** floor_log_p(n, ring.p)
            result = ring.add(result, scale * coefficient * comb(x, n))
        return result

    def lut(self, ring: ModRing) -> list[int]:
        return [self(x, ring) for x in range(ring.modulus)]
