"""Named reference operations for parity checks and external bridges."""

from .ring import ModRing


def reference_affine(matrix, vector, bias, p: int, precision: int) -> list[int]:
    return ModRing(p, precision).affine(matrix, vector, bias)
