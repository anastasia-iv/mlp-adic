from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol

from padic_nn.arithmetic import ModRing


@dataclass
class SearchState:
    parameters: list[int]
    best_parameters: list[int]
    best_loss: float
    full_evaluations: int = 0
    history: list[dict] = field(default_factory=list)
    optimizer_state: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class OptimizerProtocol(Protocol):
    name: str

    def propose(self, state: SearchState, ring: ModRing, rng) -> list[int]: ...

    def observe(self, state: SearchState, parameters: list[int], loss: float) -> None: ...
