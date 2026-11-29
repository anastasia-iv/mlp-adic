"""Budgeted exact-forward training with portable deterministic checkpoints."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

from padic_nn.arithmetic import ModRing
from padic_nn.metrics import native_metrics
from padic_nn.models.parameterized import ModelSpace
from .discrete_search import ExactBruteForce
from .protocols import SearchState


def tuple_tree(value):
    return tuple(tuple_tree(x) for x in value) if isinstance(value, list) else value


class Trainer:
    def __init__(self, space: ModelSpace, ring: ModRing, optimizer, seed: int = 0, weights=None):
        self.space, self.ring, self.optimizer = space, ring, optimizer
        self.rng = random.Random(seed)
        self.seed, self.weights = seed, (None if weights is None else list(weights))
        self.state = None
        self.elapsed_seconds = 0.0
        self.dataset_sha256 = None

    def predict(self, parameters, dataset):
        model = self.space.build(parameters, self.ring)
        return [model(x, self.ring) for x, _ in dataset]

    def evaluate(self, parameters, dataset):
        return native_metrics(self.predict(parameters, dataset), [y for _, y in dataset],
                              self.ring, self.weights)

    def fit(self, dataset, budget: int, initial_parameters=None):
        """Budget is cumulative full-dataset training forward evaluations.

        Validation and test evaluation are explicit outside this loop. A
        resumed run does not re-evaluate or consume RNG for initialization.
        """
        if budget < 1:
            raise ValueError("forward budget must be positive")
        signature = hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()
        if self.dataset_sha256 is not None and self.dataset_sha256 != signature:
            raise ValueError("checkpoint dataset does not match")
        self.dataset_sha256 = signature
        if isinstance(self.optimizer, ExactBruteForce):
            total = self.ring.modulus**self.space.parameter_count
            if total > budget:
                raise ValueError(f"full enumeration needs {total} evaluations, budget={budget}")
            budget = total
        started = time.perf_counter()
        if self.state is None:
            if initial_parameters is None:
                initial_parameters = ([0] * self.space.parameter_count if isinstance(self.optimizer, ExactBruteForce)
                                      else [self.rng.randrange(self.ring.modulus) for _ in range(self.space.parameter_count)])
            parameters = [self.ring.require_element(x) for x in initial_parameters]
            if len(parameters) != self.space.parameter_count:
                raise ValueError("wrong number of initial parameters")
            self.state = SearchState(parameters[:], parameters[:], float("inf"))
        while self.state.full_evaluations < budget:
            parameters = (self.state.parameters[:] if self.state.full_evaluations == 0
                          else self.optimizer.propose(self.state, self.ring, self.rng))
            loss = self.evaluate(parameters, dataset)["loss"]
            self.optimizer.observe(self.state, parameters, loss)
            self.state.full_evaluations += 1
            self.state.history.append({"full_evaluations": self.state.full_evaluations,
                                       "candidate_loss": loss, "best_loss": self.state.best_loss})
        self.elapsed_seconds += time.perf_counter() - started
        return self.state

    def save(self, path):
        if self.state is None:
            raise ValueError("no training state to save")
        payload = {"format_version": 1, "space": vars(self.space),
                   "ring": {"p": self.ring.p, "precision": self.ring.precision},
                   "optimizer": self.optimizer.name, "optimizer_options": vars(self.optimizer),
                   "seed": self.seed, "weights": self.weights,
                   "rng_state": self.rng.getstate(), "state": self.state.to_dict(),
                   "elapsed_seconds": self.elapsed_seconds, "dataset_sha256": self.dataset_sha256}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    def load(self, path):
        payload = json.loads(Path(path).read_text())
        if payload["format_version"] != 1:
            raise ValueError("unsupported checkpoint version")
        expected = (vars(self.space), {"p": self.ring.p, "precision": self.ring.precision},
                    self.optimizer.name, vars(self.optimizer), self.weights)
        actual = (payload["space"], payload["ring"], payload["optimizer"],
                  payload["optimizer_options"], payload["weights"])
        if expected != actual:
            raise ValueError("checkpoint architecture, ring, optimizer or loss differs")
        self.seed = payload["seed"]
        self.rng.setstate(tuple_tree(payload["rng_state"]))
        self.state = SearchState(**payload["state"])
        self.elapsed_seconds = payload["elapsed_seconds"]
        self.dataset_sha256 = payload["dataset_sha256"]
        return self
