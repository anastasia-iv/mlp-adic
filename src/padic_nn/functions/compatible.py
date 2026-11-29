"""Elementary compatible scalar maps."""

from __future__ import annotations

from collections.abc import Sequence

from padic_nn.arithmetic.ring import ModRing


def polynomial_activation(value: int, coefficients: Sequence[int], ring: ModRing) -> int:
    """Evaluate an integer-coefficient polynomial by Horner's rule in R_L."""
    result = 0
    for coefficient in reversed(coefficients):
        result = ring.add(ring.mul(result, value), coefficient)
    return result


def square(value: int, ring: ModRing) -> int:
    return ring.mul(value, value)


def cubic(value: int, ring: ModRing) -> int:
    return ring.mul(value, value, value)
