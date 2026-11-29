"""Explicit finite T-functions represented by causal digit lookup tables."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping, Sequence, Tuple

from padic_nn.arithmetic.ring import ModRing


def base_p_digits(value: int, p: int, length: int) -> list[int]:
    digits = []
    for _ in range(length):
        digits.append(value % p)
        value //= p
    return digits


@dataclass(frozen=True)
class DigitwiseTFunction:
    """One-output finite compatible map.

    Table k maps the flattened input digits through level k to output digit k.
    Full tables are intentionally restricted to tiny experiments because their
    key space grows as p**(n_inputs*(k+1)).
    """

    input_width: int
    tables: Sequence[Mapping[Tuple[int, ...], int]]

    def __call__(self, values: Sequence[int], ring: ModRing) -> int:
        if len(values) != self.input_width:
            raise ValueError("wrong input width")
        if len(self.tables) < ring.precision:
            raise ValueError("one table per output precision digit is required")
        digits = [base_p_digits(ring.normalize(x), ring.p, ring.precision) for x in values]
        output = 0
        for level in range(ring.precision):
            key = tuple(digits[column][digit] for column in range(self.input_width) for digit in range(level + 1))
            out_digit = self.tables[level][key]
            if not 0 <= out_digit < ring.p:
                raise ValueError("table outputs must be base-p digits")
            output += out_digit * ring.p**level
        return output

    @classmethod
    def from_compatible_map(cls, function, input_width: int, ring: ModRing, max_entries: int = 100_000) -> "DigitwiseTFunction":
        """Build tiny tables. The caller must supply a compatible function.

        Construction alone is not a compatibility test of the source: it
        selects the canonical representative of each prefix. Tests compare
        the resulting map to all source values at tiny precision.
        """
        if input_width < 1:
            raise ValueError("input_width must be positive")
        entries = sum(ring.p**(input_width * (k + 1)) for k in range(ring.precision))
        if entries > max_entries:
            raise ValueError(f"table requires {entries} entries; limit is {max_entries}")
        tables = []
        for level in range(ring.precision):
            table = {}
            for flat in product(range(ring.p), repeat=input_width * (level + 1)):
                values = []
                offset = 0
                for _ in range(input_width):
                    value = sum(flat[offset + j] * ring.p**j for j in range(level + 1))
                    values.append(value)
                    offset += level + 1
                output = ring.normalize(function(values, ring))
                table[flat] = (output // ring.p**level) % ring.p
            tables.append(table)
        return cls(input_width=input_width, tables=tables)


@dataclass(frozen=True)
class SparseDigitCircuit:
    """Causal digit polynomials, a restricted scalable T-function baseline.

    Each output level contains (coefficient, factors) terms; a factor is an
    (input_coordinate, source_digit) pair. No factor may read a later digit.
    Constants have an empty factor list. This sparse class is not claimed to
    represent every compatible map at fixed size.
    """

    input_width: int
    levels: Sequence[Sequence[tuple[int, Sequence[tuple[int, int]]]]]

    def __call__(self, values: Sequence[int], ring: ModRing) -> int:
        if len(values) != self.input_width or len(self.levels) < ring.precision:
            raise ValueError("circuit dimensions do not match")
        digits = [base_p_digits(ring.require_element(x), ring.p, ring.precision) for x in values]
        output = 0
        for level, terms in enumerate(self.levels[:ring.precision]):
            total = 0
            for coefficient, factors in terms:
                term = coefficient
                for coordinate, source_digit in factors:
                    if not 0 <= coordinate < self.input_width or not 0 <= source_digit <= level:
                        raise ValueError("digit circuit reads a non-causal digit")
                    term *= digits[coordinate][source_digit]
                total += term
            output += (total % ring.p) * ring.p**level
        return output
