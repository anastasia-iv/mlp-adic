"""Independent, standard-library-only reference for finite p-adic progressive KV codes.

This module certifies *prefix consistency* and *decoder-to-decoder* bounds.
It does NOT certify reconstruction error against true KV tensors, and is not
an inference kernel or a trained quantizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from random import Random
from typing import Sequence


def prime(p: int) -> bool:
    if not isinstance(p, int) or isinstance(p, bool) or p < 2:
        return False
    return all(p % i for i in range(2, int(sqrt(p)) + 1))


def valuation_difference(a: int, b: int, p: int, L: int) -> int:
    if not prime(p) or L < 1:
        raise ValueError("p must be prime and L>=1")
    q = p ** L
    if not (0 <= a < q and 0 <= b < q):
        raise ValueError("codes must be residues modulo p**L")
    delta = (a - b) % q
    if delta == 0:
        return L  # finite precision: indistinguishable codes
    v = 0
    while delta % p == 0:
        delta //= p
        v += 1
    return v


def distance(a: int, b: int, p: int, L: int) -> float:
    """Finite-code p-adic distance; exact 0 on the diagonal."""
    if a == b:
        valuation_difference(a, b, p, L)
        return 0.0
    return float(p ** (-valuation_difference(a, b, p, L)))


def project(code: Sequence[int], p: int, L: int, k: int) -> tuple[int, ...]:
    if not prime(p) or not (1 <= L and 0 <= k <= L):
        raise ValueError("invalid p, L or k")
    q = p ** L
    if any(not isinstance(z, int) or not (0 <= z < q) for z in code):
        raise ValueError("all coordinates must be integral residues in [0,p**L)")
    return tuple(z % (p ** k) for z in code)


def plane_bytes(p: int, m: int) -> int:
    """Number of bytes for one digit plane (m base-p symbols), padded to bytes."""
    if not prime(p) or m < 1:
        raise ValueError("invalid p or m")
    return max(1, ((p ** m - 1).bit_length() + 7) // 8)


def pack_prefix(code: Sequence[int], p: int, L: int, k: int) -> bytes:
    """Deterministic, prefix-decodable byte format; not optimal rate coding."""
    project(code, p, L, k)
    m = len(code)
    width = plane_bytes(p, m)
    out = bytearray()
    for j in range(k):
        plane_value = 0
        for z in reversed(code):
            plane_value = plane_value * p + (z // p ** j) % p
        out.extend(plane_value.to_bytes(width, byteorder="little"))
    return bytes(out)


def unpack_prefix(blob: bytes, p: int, m: int, k: int) -> tuple[int, ...]:
    if not prime(p) or m < 1 or k < 0:
        raise ValueError("invalid p, m or k")
    width = plane_bytes(p, m)
    if len(blob) != k * width:
        raise ValueError("incorrect number of bytes")
    code = [0] * m
    for j in range(k):
        plane = int.from_bytes(blob[j * width:(j + 1) * width], "little")
        if plane >= p ** m:
            raise ValueError("packed plane contains invalid symbols")
        for c in range(m):
            digit = plane % p
            plane //= p
            code[c] += (p ** j) * digit
    return tuple(code)


def norm(x: Sequence[float]) -> float:
    return sqrt(sum(float(t) * float(t) for t in x))


def subtract(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    return tuple(x - y for x, y in zip(a, b))


@dataclass(frozen=True)
class ProgressiveDecoder:
    """Factorized bounded digit decoder.

    codebooks[j][c][digit] is a vector of norm <= 1.
    b_j(z) = (C * rho**j / m) * sum_c codebooks[j][c][digit_j(z_c)]
    This is a conservative subclass of prefix-dependent decoders.
    """
    p: int
    L: int
    m: int
    d: int
    C: float
    rho: float
    codebooks: tuple

    def __post_init__(self) -> None:
        if not prime(self.p) or self.L < 1 or self.m < 1 or self.d < 1:
            raise ValueError("invalid p, L, m or d")
        if not (isfinite(self.C) and self.C >= 0 and isfinite(self.rho) and 0 < self.rho < 1):
            raise ValueError("C>=0 and 0<rho<1 required")
        if len(self.codebooks) != self.L:
            raise ValueError("one codebook stage per precision level required")
        for level in self.codebooks:
            if len(level) != self.m:
                raise ValueError("incorrect codebook coordinate count")
            for choices in level:
                if len(choices) != self.p:
                    raise ValueError("one vector per base-p digit required")
                for vector in choices:
                    if len(vector) != self.d or any(not isfinite(float(v)) for v in vector):
                        raise ValueError("invalid codeword vector")
                    if norm(vector) > 1 + 1e-12:
                        raise ValueError("codeword norm must be <= 1")

    @classmethod
    def random(cls, p: int, L: int, m: int, d: int, C: float, rho: float, seed: int = 0):
        if not prime(p) or L < 1 or m < 1 or d < 1:
            raise ValueError("invalid dimensions")
        rng = Random(seed)
        codebooks = []
        for _ in range(L):
            level = []
            for _ in range(m):
                choices = []
                for _ in range(p):
                    raw = [rng.uniform(-1, 1) for _ in range(d)]
                    length = norm(raw)
                    choices.append(tuple(v / length for v in raw) if length else tuple(0.0 for _ in raw))
                level.append(tuple(choices))
            codebooks.append(tuple(level))
        return cls(p, L, m, d, C, rho, tuple(codebooks))

    def stage(self, code: Sequence[int], j: int) -> tuple[float, ...]:
        if not (0 <= j < self.L) or len(code) != self.m:
            raise ValueError("invalid stage or code length")
        project(code, self.p, self.L, j + 1)
        result = [0.0] * self.d
        scale = self.C * (self.rho ** j) / self.m
        for c, z in enumerate(code):
            digit = (z // self.p ** j) % self.p
            word = self.codebooks[j][c][digit]
            for t in range(self.d):
                result[t] += scale * word[t]
        return tuple(result)

    def decode(self, code: Sequence[int], k: int) -> tuple[float, ...]:
        if not (0 <= k <= self.L) or len(code) != self.m:
            raise ValueError("invalid code or precision level")
        project(code, self.p, self.L, k)
        out = [0.0] * self.d
        for j in range(k):
            bj = self.stage(code, j)
            for t in range(self.d):
                out[t] += bj[t]
        return tuple(out)

    def tail_bound(self, k: int) -> float:
        """Upper bound on ||D_L(z)-D_k(z)||_2, for every code z."""
        if not 0 <= k <= self.L:
            raise ValueError("invalid level")
        return self.C * self.rho ** k * (1 - self.rho ** (self.L - k)) / (1 - self.rho)

    def pair_bound(self, k: int) -> float:
        """If z=z' mod p**k, bound on ||D_L(z)-D_L(z')||_2."""
        return 2 * self.tail_bound(k)


def attention(q: Sequence[float], keys: Sequence[Sequence[float]],
              values: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """One query, one attention head, no masking (keys are already past tokens)."""
    if not keys or len(keys) != len(values) or not q:
        raise ValueError("nonempty matching keys and values required")
    d = len(q)
    v = len(values[0])
    if any(len(key) != d for key in keys) or any(len(value) != v for value in values):
        raise ValueError("dimension mismatch")
    logits = [sum(x * y for x, y in zip(q, k)) / sqrt(d) for k in keys]
    shift = max(logits)
    weights = [exp(logit - shift) for logit in logits]
    total = sum(weights)
    return tuple(sum(w * val[i] for w, val in zip(weights, values)) / total for i in range(v))


def attention_error_upper_bound(q: Sequence[float],
                                keys: Sequence[Sequence[float]], values: Sequence[Sequence[float]],
                                new_keys: Sequence[Sequence[float]], new_values: Sequence[Sequence[float]]) -> float:
    """For fixed q: ||O-O'||_2 <= eps_V + 2 Vmax ||q|| eps_K / sqrt(d).

    eps_K/V are maximum Euclidean reconstruction differences per cached token.
    This is not a full-network output/perplexity bound.
    """
    if not keys or not (len(keys) == len(values) == len(new_keys) == len(new_values)):
        raise ValueError("unequal token counts")
    d = len(q)
    if d == 0 or any(len(k) != d for k in list(keys) + list(new_keys)):
        raise ValueError("invalid query/key dimensions")
    if any(len(a) != len(b) for a, b in zip(values, new_values)):
        raise ValueError("value dimensions differ")
    eps_k = max(norm(subtract(a, b)) for a, b in zip(keys, new_keys))
    eps_v = max(norm(subtract(a, b)) for a, b in zip(values, new_values))
    v_max = max(norm(v) for v in values)
    return eps_v + 2 * v_max * norm(q) * eps_k / sqrt(d)
