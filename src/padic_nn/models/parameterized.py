"""Flat integer parameter spaces; optimization is independent of architecture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from padic_nn.arithmetic import ModRing
from padic_nn.functions.compatible import polynomial_activation, square
from .affine import AffineLayer
from .gated_resnet import GatedBlock, GatedResNet
from .scalar_mlp import ScalarMLP


@dataclass(frozen=True)
class ModelSpace:
    family: str
    input_width: int = 1
    width: int = 2
    depth: int = 1

    def __post_init__(self):
        if min(self.input_width, self.width, self.depth) < 1:
            raise ValueError("all model dimensions must be positive")
        if self.family not in {"affine", "scalar", "gated", "polynomial", "bilinear"}:
            raise ValueError(f"unknown family: {self.family}")

    @property
    def parameter_count(self) -> int:
        n, d = self.input_width, self.width
        if self.family == "affine":
            return n + 1
        if self.family == "polynomial":
            return 1 + n + n * (n + 1) // 2
        if self.family == "bilinear":
            return 3 * (n + 1)
        if self.family == "scalar":
            return d * (n + 1) + (self.depth - 1) * d * (d + 1) + d + 1
        return d * (n + 1) + self.depth * (4 * d * d + 3 * d) + d + 1

    def build(self, parameters: Sequence[int], ring: ModRing):
        if len(parameters) != self.parameter_count:
            raise ValueError("wrong number of model parameters")
        params = iter(ring.normalize(x) for x in parameters)

        def matrix(rows, columns):
            return [[next(params) for _ in range(columns)] for _ in range(rows)]

        def affine(rows, columns):
            return AffineLayer(matrix(rows, columns), [next(params) for _ in range(rows)])

        if self.family == "affine":
            return affine(1, self.input_width)
        if self.family == "polynomial":
            coefficients = list(params)
            def evaluate(x, r):
                if len(x) != self.input_width:
                    raise ValueError("quadratic baseline input width mismatch")
                for value in x:
                    r.require_element(value)
                if self.input_width == 1:
                    return [polynomial_activation(x[0], coefficients, r)]
                result = coefficients[0]
                for i in range(self.input_width):
                    result = r.add(result, r.mul(coefficients[1+i], x[i]))
                index = 1 + self.input_width
                for i in range(self.input_width):
                    for j in range(i, self.input_width):
                        result = r.add(result, r.mul(coefficients[index], x[i], x[j]))
                        index += 1
                return [result]
            return evaluate
        if self.family == "bilinear":
            left, right, linear = (affine(1, self.input_width) for _ in range(3))
            return lambda x, r: [r.add(r.mul(left(x, r)[0], right(x, r)[0]), linear(x, r)[0])]
        encoder = affine(self.width, self.input_width)
        if self.family == "scalar":
            layers = [encoder] + [affine(self.width, self.width) for _ in range(self.depth - 1)]
            layers.append(affine(1, self.width))
            return ScalarMLP(layers, [square] * self.depth)
        blocks = []
        for _ in range(self.depth):
            u, v, c = (affine(self.width, self.width) for _ in range(3))
            blocks.append(GatedBlock(u.weight, u.bias, v.weight, v.bias, c.weight, c.bias,
                                     matrix(self.width, self.width)))
        return GatedResNet(encoder, blocks, affine(1, self.width))
