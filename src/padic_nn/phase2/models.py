"""Candidate-batched M0/M1/M2 and a triangular digit-polynomial M3.

M2 has exactly the pilot's parameter layout. M3 is a restricted, explicitly
specified digit circuit, NOT a claim to enumerate all compatible maps.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import torch

from padic_nn.models.parameterized import ModelSpace
from .backend import ExactBackend


@dataclass(frozen=True)
class Space:
    family: str = "gated"
    input_width: int = 2
    width: int = 16
    depth: int = 2

    def __post_init__(self):
        if self.family not in {"affine", "scalar", "gated", "polynomial", "digit"}:
            raise ValueError("unknown architecture")
        if any(type(n) is not int or n < 1 for n in (self.input_width, self.width, self.depth)):
            raise ValueError("positive dimensions required")

    def monomials(self):
        # width is the total polynomial coefficient count; increase it for a
        # parameter-matched comparator (report degree and actual count).
        result = [()]
        degree = 1
        while len(result) < self.width:
            result.extend(combinations_with_replacement(range(self.input_width), degree))
            degree += 1
        return result[:self.width]

    def digit_terms(self, level):
        n = self.input_width*(level+1)
        return [()] + [(i,) for i in range(n)] + list(combinations_with_replacement(range(n), 2))[:self.width]

    def blocks(self, precision):
        """Disjoint structured ranges for digit/block search and audit."""
        if self.family == "digit":
            sizes = [(f"output_digit_{k}", len(self.digit_terms(k))) for k in range(precision)]
        elif self.family == "polynomial":
            sizes = [("coefficients", self.width)]
        else:
            sizes = []
            def affine(name, rows, cols):
                sizes.extend([(name+".weight", rows*cols), (name+".bias", rows)])
            if self.family == "affine":
                affine("head", 1, self.input_width)
            else:
                affine("encoder", self.width, self.input_width)
                if self.family == "scalar":
                    for d in range(self.depth-1):
                        affine(f"hidden_{d}", self.width, self.width)
                else:
                    for d in range(self.depth):
                        for name in ("U", "V", "C"):
                            affine(f"block_{d}.{name}", self.width, self.width)
                        sizes.append((f"block_{d}.W", self.width**2))
                affine("decoder", 1, self.width)
        offset, blocks = 0, []
        for name, size in sizes:
            blocks.append({"name": name, "start": offset, "stop": offset+size})
            offset += size
        return blocks

    def count(self, precision):
        return self.blocks(precision)[-1]["stop"]

    def reference(self, theta, x, ring):
        if len(theta) != self.count(ring.precision) or len(x) != self.input_width:
            raise ValueError("wrong parameter/input dimensions")
        for v in x:
            ring.require_element(v)
        if self.family not in {"digit", "polynomial"}:
            return ModelSpace(self.family, self.input_width, self.width, self.depth).build(theta, ring)(x, ring)
        if self.family == "polynomial":
            total = 0
            for coeff, term in zip(theta, self.monomials()):
                value = int(coeff)
                for j in term:
                    value *= x[j]
                total += value
            return [total % ring.modulus]
        offset, result = 0, 0
        for k in range(ring.precision):
            digits = [(v//ring.p**j) % ring.p for v in x for j in range(k+1)]
            value = 0
            for term in self.digit_terms(k):
                a = theta[offset]
                offset += 1
                for j in term:
                    a *= digits[j]
                value += a
            result += ring.p**k * (value % ring.p)
        return [result]


def forward(space, theta, x, ring, backend="safe", relaxed=False):
    """theta[C,P], x[B,I] -> [C,B,1]; no candidate loop in GPU model."""
    if theta.ndim != 2 or x.ndim != 2 or theta.shape[1] != space.count(ring.precision) or x.shape[1] != space.input_width:
        raise ValueError("wrong candidate/parameter/input dimensions")
    q = ring.modulus
    engine = ExactBackend(q, backend)
    if relaxed:
        if space.family == "digit":
            raise ValueError("no real surrogate defined for triangular digit circuit")
        theta = theta.remainder(q)
        x = x.to(theta.dtype)
        add = lambda a, b: (a+b).remainder(q)
        mul = lambda a, b: (a*b).remainder(q)
        affine = lambda a, w, b: (torch.bmm(a, w.transpose(1, 2))+b[:, None, :]).remainder(q)
    else:
        theta, x = engine.canonical(theta), engine.canonical(x)
        add, mul, affine = engine.add, engine.mul, engine.affine
    candidates = theta.shape[0]
    inputs = x[None].expand(candidates, -1, -1)
    offset = 0

    def take(rows, cols, bias=True):
        nonlocal offset
        w = theta[:, offset:offset+rows*cols].reshape(candidates, rows, cols)
        offset += rows*cols
        if bias:
            b = theta[:, offset:offset+rows]
            offset += rows
        else:
            b = torch.zeros((candidates, rows), dtype=theta.dtype, device=theta.device)
        return w, b

    if space.family == "polynomial":
        # Compute shared monomial features once per degree, not separately
        # for every candidate/coefficient. Each feature product is reduced.
        terms = space.monomials()
        features = torch.ones((x.shape[0], 1), dtype=theta.dtype, device=theta.device)
        lookup, cursor = {(): 0}, 1
        while cursor < len(terms):
            stop = cursor
            degree = len(terms[cursor])
            while stop < len(terms) and len(terms[stop]) == degree:
                stop += 1
            parents = [lookup[term[:-1]] for term in terms[cursor:stop]]
            columns = [term[-1] for term in terms[cursor:stop]]
            extra = mul(features[:, parents], x[:, columns])
            features = torch.cat((features, extra), -1)
            lookup.update({term: j for j, term in enumerate(terms[cursor:stop], cursor)})
            cursor = stop
        return affine(features[None].expand(candidates, -1, -1), theta[:, None, :],
                      torch.zeros((candidates, 1), dtype=theta.dtype, device=theta.device))
    if space.family == "digit":
        result = torch.zeros((*inputs.shape[:2], 1), dtype=torch.int64, device=x.device)
        # Work modulo p inside each digit polynomial. This also guards
        # coefficient*digit products for every supported final modulus.
        for k in range(ring.precision):
            digits = torch.stack([(x[:, i]//ring.p**j) % ring.p
                                  for i in range(space.input_width) for j in range(k+1)], -1)
            value = torch.zeros_like(result)
            for term in space.digit_terms(k):
                a = theta[:, None, offset:offset+1] % ring.p
                offset += 1
                for index in term:
                    a = (a * digits[None, :, index:index+1]) % ring.p
                value = (value+a) % ring.p
            result = result+ring.p**k*value
        return result
    if space.family == "affine":
        return affine(inputs, *take(1, space.input_width))
    h = affine(inputs, *take(space.width, space.input_width))
    if space.family == "scalar":
        h = mul(h, h)
        for _ in range(space.depth-1):
            h = affine(h, *take(space.width, space.width))
            h = mul(h, h)
    else:
        for _ in range(space.depth):
            u, v, c = (affine(h, *take(space.width, space.width)) for _ in range(3))
            z = add(mul(u, v), c)
            h = add(h, affine(z, *take(space.width, space.width, bias=False)))
    return affine(h, *take(1, space.width))
