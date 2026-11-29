"""Finite residue-ring arithmetic used by every native model.

The implementation deliberately uses Python integers as the reference
backend.  This makes reduction exact and avoids pre-modulo int64 overflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Iterable, Sequence


def is_prime(n: int) -> bool:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 2
    return True


@dataclass(frozen=True, slots=True)
class ModRing:
    """The finite ring R_L = Z / p**L Z with canonical representatives."""

    p: int
    precision: int

    def __post_init__(self) -> None:
        if not is_prime(self.p):
            raise ValueError(f"p must be prime, got {self.p!r}")
        if isinstance(self.precision, bool) or not isinstance(self.precision, int):
            raise TypeError("precision must be an integer")
        if self.precision < 1:
            raise ValueError("precision must be at least one")

    @property
    def modulus(self) -> int:
        return self.p**self.precision

    def normalize(self, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("ring elements must be integers")
        return value % self.modulus

    def require_element(self, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("ring elements must be integers")
        if not 0 <= value < self.modulus:
            raise ValueError(f"expected canonical representative in [0, {self.modulus})")
        return value

    def add(self, *values: int) -> int:
        return sum(self.normalize(value) for value in values) % self.modulus

    def sub(self, left: int, right: int) -> int:
        return (self.normalize(left) - self.normalize(right)) % self.modulus

    def mul(self, *values: int) -> int:
        result = 1
        for value in values:
            result = (result * self.normalize(value)) % self.modulus
        return result

    def pow(self, value: int, exponent: int) -> int:
        value = self.normalize(value)
        if isinstance(exponent, bool) or not isinstance(exponent, int):
            raise TypeError("exponent must be an integer")
        if exponent < 0:
            return pow(self.inverse(value), -exponent, self.modulus)
        return pow(value, exponent, self.modulus)

    def is_unit(self, value: int) -> bool:
        return gcd(self.normalize(value), self.p) == 1

    def inverse(self, value: int) -> int:
        value = self.normalize(value)
        if not self.is_unit(value):
            raise ValueError(f"{value} is not a unit modulo {self.modulus}")
        return pow(value, -1, self.modulus)

    def project(self, value: int, precision: int) -> int:
        return self.normalize(value) % self.lower_ring(precision).modulus

    def lower_ring(self, precision: int) -> "ModRing":
        if not 1 <= precision <= self.precision:
            raise ValueError("target precision must lie in [1, L]")
        return ModRing(self.p, precision)

    def dot(self, left: Sequence[int], right: Sequence[int]) -> int:
        if len(left) != len(right):
            raise ValueError("dot-product dimensions differ")
        # Reduce every term: exact even when an equivalent int64 sum overflows.
        return sum((self.normalize(a) * self.normalize(b)) % self.modulus for a, b in zip(left, right)) % self.modulus

    def matvec(self, matrix: Sequence[Sequence[int]], vector: Sequence[int]) -> list[int]:
        return [self.dot(row, vector) for row in matrix]

    def affine(
        self,
        matrix: Sequence[Sequence[int]],
        vector: Sequence[int],
        bias: Sequence[int],
    ) -> list[int]:
        if len(matrix) != len(bias):
            raise ValueError("one bias is required per output row")
        return [self.add(value, b) for value, b in zip(self.matvec(matrix, vector), bias)]

    def normalize_vector(self, values: Iterable[int]) -> list[int]:
        return [self.normalize(value) for value in values]
