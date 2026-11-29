"""Checks for finite-level compatibility and projective commutation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from .ring import ModRing


VectorMap = Callable[[Sequence[int], ModRing], Sequence[int]]


def commutes_with_projection(
    function: VectorMap,
    inputs: Iterable[Sequence[int]],
    high_ring: ModRing,
    low_precision: int,
) -> bool:
    low_ring = high_ring.lower_ring(low_precision)
    for vector in inputs:
        high_output = function(vector, high_ring)
        low_input = [high_ring.project(x, low_precision) for x in vector]
        low_output = function(low_input, low_ring)
        if [high_ring.project(y, low_precision) for y in high_output] != list(low_output):
            return False
    return True


def exhaustive_scalar_compatibility(values: Sequence[int], ring: ModRing) -> bool:
    """Check that a scalar LUT defines a 1-Lipschitz map on R_L."""
    if len(values) != ring.modulus:
        raise ValueError("LUT must contain exactly p**L entries")
    for precision in range(1, ring.precision + 1):
        modulus = ring.p**precision
        for x in range(ring.modulus):
            for y in range(x % modulus, ring.modulus, modulus):
                if (values[x] - values[y]) % modulus:
                    return False
    return True
