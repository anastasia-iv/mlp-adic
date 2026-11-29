"""Exact bilinear gates and the M2 residual architecture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from padic_nn.arithmetic.ring import ModRing
from .affine import AffineLayer


@dataclass(frozen=True)
class GatedBlock:
    u: Sequence[Sequence[int]]
    a: Sequence[int]
    v: Sequence[Sequence[int]]
    b: Sequence[int]
    c_matrix: Sequence[Sequence[int]]
    c_bias: Sequence[int]
    output: Sequence[Sequence[int]]
    residual_scale: int = 1

    def gate(self, state: Sequence[int], ring: ModRing) -> list[int]:
        left = ring.affine(self.u, state, self.a)
        right = ring.affine(self.v, state, self.b)
        linear = ring.affine(self.c_matrix, state, self.c_bias)
        if not (len(left) == len(right) == len(linear)):
            raise ValueError("gate branches must have the same width")
        return [ring.add(ring.mul(x, y), z) for x, y, z in zip(left, right, linear)]

    def __call__(self, state: Sequence[int], ring: ModRing) -> list[int]:
        update = ring.matvec(self.output, self.gate(state, ring))
        if len(update) != len(state):
            raise ValueError("residual update width must equal state width")
        return [ring.add(x, self.residual_scale * dx) for x, dx in zip(state, update)]


@dataclass(frozen=True)
class GatedResNet:
    encoder: AffineLayer
    blocks: Sequence[GatedBlock]
    decoder: AffineLayer

    def __call__(self, vector: Sequence[int], ring: ModRing) -> list[int]:
        state = self.encoder(vector, ring)
        for block in self.blocks:
            state = block(state, ring)
        return self.decoder(state, ring)


def boolean_gate_network(kind: str) -> GatedResNet:
    """Construct AND/XOR/NOT/NAND exactly over F_2.

    Hidden state is [x, y, accumulator].  The bilinear branch writes xy into
    the initially-zero accumulator.  The decoder selects the requested affine
    combination.  Correctness is only asserted at p=2,L=1 by tests.
    """
    encoder = AffineLayer([[1, 0], [0, 1], [0, 0]], [0, 0, 0])
    block = GatedBlock(
        u=[[1, 0, 0]], a=[0],
        v=[[0, 1, 0]], b=[0],
        c_matrix=[[0, 0, 0]], c_bias=[0],
        output=[[0], [0], [1]],
    )
    decoders = {
        "and": AffineLayer([[0, 0, 1]], [0]),
        "xor": AffineLayer([[1, 1, 0]], [0]),
        "not_x": AffineLayer([[1, 0, 0]], [1]),
        "nand": AffineLayer([[0, 0, 1]], [1]),
    }
    try:
        decoder = decoders[kind]
    except KeyError as error:
        raise ValueError(f"unknown Boolean gate {kind!r}") from error
    return GatedResNet(encoder, [block], decoder)
