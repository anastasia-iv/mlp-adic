from __future__ import annotations

from math import isfinite

from padic_nn.arithmetic import ModRing, padic_norm, padic_valuation, vector_padic_norm


def native_metrics(predictions, targets, ring: ModRing, weights=None) -> dict:
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("predictions and targets must have equal, positive size")
    if any(len(a) != len(b) or not a for a, b in zip(predictions, targets)):
        raise ValueError("output vector dimensions must agree and be positive")
    if len({len(x) for x in predictions}) != 1:
        raise ValueError("output dimension must be constant")
    weights = [1 / ring.precision] * ring.precision if weights is None else list(weights)
    if len(weights) != ring.precision or any(not isfinite(x) or x <= 0 for x in weights):
        raise ValueError("one finite, positive weight per level is required")
    if abs(sum(weights) - 1) > 1e-10:
        raise ValueError("level weights must sum to one")
    residuals = [[ring.sub(a, b) for a, b in zip(prediction, target)]
                 for prediction, target in zip(predictions, targets)]
    flat = [x for row in residuals for x in row]
    per_coordinate = [sum(x % ring.p**k == 0 for x in flat) / len(flat)
                      for k in range(1, ring.precision + 1)]
    joint = [sum(all(x % ring.p**k == 0 for x in row) for row in residuals) / len(residuals)
             for k in range(1, ring.precision + 1)]
    return {
        "level_exact_accuracy": joint,
        "level_coordinate_accuracy": per_coordinate,
        "loss": sum(w * (1 - accuracy) for w, accuracy in zip(weights, joint)),
        "mean_valuation": sum(padic_valuation(x, ring) for x in flat) / len(flat),
        "mean_padic_norm": sum(padic_norm(x, ring) for x in flat) / len(flat),
        "mean_max_padic_norm": sum(vector_padic_norm(row, ring) for row in residuals) / len(residuals),
        "exact_accuracy": joint[-1],
    }
