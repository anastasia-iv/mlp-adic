"""Truncated valuations and norms for exact residues."""

from __future__ import annotations

from typing import Iterable

from .ring import ModRing


def padic_valuation(value: int, ring: ModRing) -> int:
    """Return v_{p,L}; the zero residue has the sentinel valuation L."""
    residue = ring.normalize(value)
    if residue == 0:
        return ring.precision
    valuation = 0
    while residue % ring.p == 0:
        residue //= ring.p
        valuation += 1
    return valuation


def padic_norm(value: int, ring: ModRing) -> float:
    """Norm of a known residue; exact zero maps to 0, not p**(-L)."""
    residue = ring.normalize(value)
    if residue == 0:
        return 0.0
    return float(ring.p ** (-padic_valuation(residue, ring)))


def vector_padic_norm(values: Iterable[int], ring: ModRing) -> float:
    return max((padic_norm(value, ring) for value in values), default=0.0)
