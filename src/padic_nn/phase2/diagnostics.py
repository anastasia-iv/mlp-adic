"""Finite-sample obstructions and metrics, using Python integers only."""

from collections import Counter, defaultdict
from itertools import product

from padic_nn.arithmetic import ModRing


def feasibility(pairs, ring):
    if not pairs:
        raise ValueError("empty split")
    n, m = len(pairs[0][0]), len(pairs[0][1])
    for x, y in pairs:
        if len(x) != n or len(y) != m:
            raise ValueError("ragged dataset")
        for value in (*x, *y):
            ring.require_element(value)
    levels = []
    for k in range(1, ring.precision + 1):
        q = ring.p**k
        groups = defaultdict(Counter)
        targets = Counter()
        for x, y in pairs:
            target = tuple(v % q for v in y)
            groups[tuple(v % q for v in x)][target] += 1
            targets[target] += 1
        conflicts = sum((sum(g.values())**2 - sum(v*v for v in g.values())) // 2
                        for g in groups.values())
        levels.append({"k": k, "C_k": conflicts,
                       "U_k": sum(max(g.values()) for g in groups.values()) / len(pairs),
                       "input_prefix_frequencies": {str(x): sum(g.values()) for x, g in groups.items()},
                       "target_prefix_frequencies": {str(y): v for y, v in targets.items()},
                       "input_collision_pairs": sum(s*(s-1)//2 for s in map(lambda g: sum(g.values()), groups.values())),
                       "majority_target_fraction": max(targets.values()) / len(pairs)})
    return {"N": len(pairs), "levels": levels,
            "scope": "code equality only; not a bound after an arbitrary real decoder",
            "incompatible_observed_pairs": any(row["C_k"] for row in levels)}


def exhaustive_table_oracle(pairs, ring, input_width=1, max_tables=100000):
    """Independent exhaustive compatible scalar-output tables; tiny spaces ONLY.

    Each node at digit level k chooses an output digit indexed by an input
    prefix of length k+1. Enumeration is exponential and refused before work.
    U_k is only an upper bound: independent modal choices can violate
    ancestor-prefix constraints, so even the level-k bound may be loose.
    """
    nodes = [(k, x) for k in range(ring.precision)
             for x in product(range(ring.p**(k+1)), repeat=input_width)]
    count = ring.p**len(nodes)
    if count > max_tables:
        raise ValueError(f"oracle requires {count} tables > {max_tables}")
    best = [0.0] * ring.precision
    for digits in product(range(ring.p), repeat=len(nodes)):
        lookup = dict(zip(nodes, digits))
        predictions = [[sum(ring.p**k * lookup[k, tuple(v % ring.p**(k+1) for v in x)]
                            for k in range(ring.precision))] for x, _ in pairs]
        for k in range(1, ring.precision + 1):
            acc = sum(a[0] % ring.p**k == y[0] % ring.p**k
                      for a, (_, y) in zip(predictions, pairs)) / len(pairs)
            best[k-1] = max(best[k-1], acc)
    bound = [row["U_k"] for row in feasibility(pairs, ring)["levels"]]
    return {"tables": count, "best_Acc_k": best, "U_k": bound,
            "bound_tight_at_k": [a == b for a, b in zip(best, bound)]}


def metrics(predictions, pairs, ring):
    if not pairs or len(predictions) != len(pairs):
        raise ValueError("predictions and nonempty targets must align")
    width = len(pairs[0][1])
    if any(len(a) != width for a in predictions):
        raise ValueError("output width mismatch")
    exact, finite, norms = 0, Counter(), []
    for a, (_, y) in zip(predictions, pairs):
        sample_norm = 0.0
        for u, v in zip(a, y):
            ring.require_element(u)
            ring.require_element(v)
            residual = (u-v) % ring.modulus
            if not residual:
                exact += 1
                continue
            valuation = 0
            while residual % ring.p == 0:
                valuation += 1
                residual //= ring.p
            finite[valuation] += 1
            sample_norm = max(sample_norm, ring.p**(-valuation))
        norms.append(sample_norm)
    acc = [sum(all((a-b) % ring.p**k == 0 for a, b in zip(pred, y))
               for pred, (_, y) in zip(predictions, pairs)) / len(pairs)
           for k in range(1, ring.precision+1)]
    return {"Acc_k": acc, "ExactAcc": acc[-1], "Mismatch_k": [1-v for v in acc],
            "fully_exact_fraction": acc[-1], "exact_residual_coordinates": exact,
            "finite_valuation_counts": dict(finite), "normalized_padic_error": sum(norms)/len(norms),
            "max_padic_error": max(norms)}


def failure_label(diagnostic, known_representation=False, obstruction=None):
    if diagnostic["incompatible_observed_pairs"]:
        return {"label": "unrealizable", "evidence": "observed conflicting prefixes"}
    if obstruction:
        return {"label": "unexpressed", "evidence": obstruction}
    if known_representation:
        return {"label": "not_found", "evidence": "constructive teacher in the student family"}
    return {"label": "undetermined", "evidence": "no incompatibility/expressivity certificate"}
