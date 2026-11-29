from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from padic_nn.arithmetic.ring import ModRing


@dataclass(frozen=True)
class AffineLayer:
    weight: Sequence[Sequence[int]]
    bias: Sequence[int]

    def __call__(self, vector: Sequence[int], ring: ModRing) -> list[int]:
        for value in vector:
            ring.require_element(value)
        return ring.affine(self.weight, vector, self.bias)

    def projected(self, ring: ModRing) -> "AffineLayer":
        return AffineLayer(
            [[ring.normalize(x) for x in row] for row in self.weight],
            [ring.normalize(x) for x in self.bias],
        )
