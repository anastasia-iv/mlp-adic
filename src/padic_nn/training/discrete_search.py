"""Small discrete controls; none is claimed as a new p-adic optimizer."""

from __future__ import annotations

from dataclasses import dataclass

from .protocols import SearchState


def replace_parameter_digit(parameters, coordinate, level, digit, p):
    candidate = list(parameters)
    power = p**level
    old = (candidate[coordinate] // power) % p
    candidate[coordinate] += (digit - old) * power
    return candidate


class SearchBase:
    name = "base"

    def observe(self, state: SearchState, parameters, loss):
        # Accept equal-loss moves for digit-search exploration. The best
        # checkpoint itself changes only on a strict improvement.
        if loss <= state.best_loss:
            state.parameters = list(parameters)
        if loss < state.best_loss:
            state.best_loss = loss
            state.best_parameters = list(parameters)


class ExactBruteForce(SearchBase):
    name = "exact_brute_force"

    def propose(self, state, ring, rng):
        index = state.full_evaluations
        parameters = []
        for _ in state.parameters:
            parameters.append(index % ring.modulus)
            index //= ring.modulus
        return parameters


class RandomDigitSearch(SearchBase):
    name = "random_digit"

    def propose(self, state, ring, rng):
        coordinate = rng.randrange(len(state.parameters))
        level = rng.randrange(ring.precision)
        old = (state.parameters[coordinate] // ring.p**level) % ring.p
        digit = (old + rng.randrange(1, ring.p)) % ring.p
        return replace_parameter_digit(state.parameters, coordinate, level, digit, ring.p)


class CoordinateDigitSearch(SearchBase):
    name = "coordinate_digit"

    def propose(self, state, ring, rng):
        index = max(0, state.full_evaluations - 1)
        digit_delta = index % (ring.p - 1) + 1
        slot = index // (ring.p - 1)
        # Lower digits across all parameters first, then the next level.
        coordinate = slot % len(state.parameters)
        level = (slot // len(state.parameters)) % ring.precision
        old = (state.parameters[coordinate] // ring.p**level) % ring.p
        digit = (old + digit_delta) % ring.p
        return replace_parameter_digit(state.parameters, coordinate, level, digit, ring.p)


@dataclass
class BeamDigitSearch(SearchBase):
    """Bounded beam over successive parameter digits, recycling on completion."""

    width: int = 4
    name = "beam_digit"

    def __post_init__(self):
        if self.width < 1:
            raise ValueError("beam width must be positive")

    def propose(self, state, ring, rng):
        meta = state.optimizer_state
        if not meta.get("queue"):
            elites = meta.get("scored", [[state.best_loss, state.best_parameters]])
            unique = {}
            for loss, parameters in elites:
                key = tuple(parameters)
                unique[key] = min(loss, unique.get(key, float("inf")))
            parents = sorted(unique.items(), key=lambda item: (item[1], item[0]))[:self.width]
            stage = meta.get("stage", 0)
            coordinate = stage % len(state.parameters)
            level = (stage // len(state.parameters)) % ring.precision
            meta["queue"] = [replace_parameter_digit(parent, coordinate, level, digit, ring.p)
                             for parent, _ in parents for digit in range(ring.p)]
            meta["scored"] = []
            meta["stage"] = stage + 1
        return meta["queue"].pop(0)

    def observe(self, state, parameters, loss):
        super().observe(state, parameters, loss)
        state.optimizer_state.setdefault("scored", []).append([loss, list(parameters)])
