"""Overflow-guarded exact modular operations for torch.int64 tensors."""

from __future__ import annotations

from .ring import ModRing

INT64_MAX = 2**63 - 1


def int64_dot_bound(width: int, modulus: int, include_bias: bool = False) -> int:
    if width < 0:
        raise ValueError("width cannot be negative")
    return width * (modulus - 1) ** 2 + ((modulus - 1) if include_bias else 0)


def assert_safe_int64_dot(width: int, ring: ModRing, include_bias: bool = False) -> None:
    if ring.modulus > INT64_MAX:
        raise OverflowError("modulus cannot be represented by torch.int64")
    bound = int64_dot_bound(width, ring.modulus, include_bias)
    if bound > INT64_MAX:
        raise OverflowError(
            f"int64 dot may overflow before reduction: bound={bound}, max={INT64_MAX}"
        )


def modular_matmul(left, right, ring: ModRing):
    import torch

    if left.dtype != torch.int64 or right.dtype != torch.int64:
        raise TypeError("exact torch backend requires torch.int64")
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("incompatible matrix shapes")
    assert_safe_int64_dot(left.shape[1], ring)
    if torch.any(left < 0) or torch.any(left >= ring.modulus):
        raise ValueError("left tensor contains non-canonical residues")
    if torch.any(right < 0) or torch.any(right >= ring.modulus):
        raise ValueError("right tensor contains non-canonical residues")
    return torch.remainder(left @ right, ring.modulus)


def modular_add(left, right, ring: ModRing):
    import torch
    if left.dtype != torch.int64 or right.dtype != torch.int64:
        raise TypeError("exact torch backend requires torch.int64")
    if 2 * (ring.modulus - 1) > INT64_MAX:
        raise OverflowError("int64 addition may overflow before reduction")
    for tensor in (left, right):
        if torch.any(tensor < 0) or torch.any(tensor >= ring.modulus):
            raise ValueError("tensor contains non-canonical residues")
    return torch.remainder(left + right, ring.modulus)


def modular_multiply(left, right, ring: ModRing):
    import torch
    if left.dtype != torch.int64 or right.dtype != torch.int64:
        raise TypeError("exact torch backend requires torch.int64")
    assert_safe_int64_dot(1, ring)
    for tensor in (left, right):
        if torch.any(tensor < 0) or torch.any(tensor >= ring.modulus):
            raise ValueError("tensor contains non-canonical residues")
    return torch.remainder(left * right, ring.modulus)
