"""Causal polynomial mixer with integer modular scores and no normalizer."""

from dataclasses import dataclass

from .affine import AffineLayer


@dataclass(frozen=True)
class CausalPolynomialMixer:
    query: AffineLayer
    key: AffineLayer
    value: AffineLayer

    def __call__(self, sequence, ring):
        queries = [self.query(h, ring) for h in sequence]
        keys = [self.key(h, ring) for h in sequence]
        values = [self.value(h, ring) for h in sequence]
        output = []
        for i, query in enumerate(queries):
            mixed = [0] * len(values[i])
            for j in range(i + 1):
                score = ring.dot(query, keys[j])
                mixed = [ring.add(previous, ring.mul(score, value)) for previous, value in zip(mixed, values[j])]
            output.append(mixed)
        return output
