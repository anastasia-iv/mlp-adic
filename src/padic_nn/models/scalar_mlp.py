from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from padic_nn.arithmetic.ring import ModRing
from .affine import AffineLayer

Activation = Callable[[int, ModRing], int]


@dataclass(frozen=True)
class ScalarMLP:
    layers: Sequence[AffineLayer]
    activations: Sequence[Activation]

    def __post_init__(self) -> None:
        if len(self.activations) not in {len(self.layers), max(0, len(self.layers) - 1)}:
            raise ValueError("provide activations for every layer or every non-output layer")

    def __call__(self, vector: Sequence[int], ring: ModRing) -> list[int]:
        state = list(vector)
        for index, layer in enumerate(self.layers):
            state = layer(state, ring)
            if index < len(self.activations):
                activation = self.activations[index]
                state = [activation(value, ring) for value in state]
        return state
