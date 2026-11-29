from __future__ import annotations

import hashlib
import json
import random
from itertools import product

from padic_nn.arithmetic import ModRing


def polynomial_target(x, ring: ModRing):
    return [ring.add(1, 3 * x[0], 2 * x[0] * x[0])]


def product_target(x, ring: ModRing):
    return [ring.add(ring.mul(x[0], x[1]), x[2])]


def task_data(task: str, ring: ModRing, seed: int, max_samples: int = 96) -> dict:
    functions = {"polynomial": (1, polynomial_target), "product": (3, product_target),
                 "recurrence": (2, lambda x, r: [r.add(r.mul(x[0], x[1]), 1)]),
                 "right_shift": (1, lambda x, r: [x[0] // r.p])}
    if task not in functions:
        raise ValueError(f"unknown task: {task}")
    width, function = functions[task]
    total = ring.modulus**width
    if total < 8:
        raise ValueError("need at least eight distinct inputs for disjoint splits")
    rng = random.Random(seed)
    # Avoid materializing a large Cartesian space.
    indices = rng.sample(range(total), min(total, max_samples))
    vectors = []
    for index in indices:
        vector = []
        for _ in range(width):
            vector.append(index % ring.modulus)
            index //= ring.modulus
        vectors.append(vector)
    pairs = [(x, function(x, ring)) for x in vectors]
    n_train, n_validation = max(1, len(pairs) // 2), max(1, len(pairs) // 4)
    splits = {"train": pairs[:n_train], "validation": pairs[n_train:n_train+n_validation],
              "test": pairs[n_train+n_validation:]}
    manifest = {"task": task, "formula": {"polynomial": "1+3*x+2*x*x",
                "product": "x*y+z", "recurrence": "s*u+1", "right_shift": "floor(x/p)"}[task],
                "p": ring.p, "L": ring.precision, "seed": seed,
                "input_width": width, "generator": "python.random.Random.sample-v1",
                "splits": {key: [x for x, _ in pairs] for key, pairs in splits.items()}}
    manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return {**splits, "manifest": manifest}


def boolean_data(kind: str, width: int = 2):
    functions = {"and": lambda x: x[0] * x[1], "nand": lambda x: 1 - x[0] * x[1],
                 "xor": lambda x: sum(x) % 2, "parity": lambda x: sum(x) % 2,
                 "not": lambda x: 1-x[0], "carry": lambda x: x[0] * x[1]}
    return [(list(x), [functions[kind](x)]) for x in product((0, 1), repeat=width)]
