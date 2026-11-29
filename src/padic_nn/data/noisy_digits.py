from __future__ import annotations

import random

from padic_nn.arithmetic import ModRing


def perturb(value: int, ring: ModRing, level: int, rng: random.Random) -> int:
    """Add p**level * xi; the first level digits are preserved exactly."""
    if not 0 <= level <= ring.precision:
        raise ValueError("noise level must lie in [0, L]")
    return ring.add(value, ring.p**level * rng.randrange(ring.modulus))


def replace_digit(value: int, ring: ModRing, level: int, rng: random.Random) -> int:
    if not 0 <= level < ring.precision:
        raise ValueError("digit level must lie in [0, L)")
    old = (value // ring.p**level) % ring.p
    return ring.add(value, (rng.randrange(ring.p) - old) * ring.p**level)
