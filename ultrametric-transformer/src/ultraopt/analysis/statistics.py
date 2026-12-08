import itertools
import math
import numpy as np


def describe(values):
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("finite nonempty observations required")
    result = {"n": len(x), "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else None,
              "bootstrap_mean_95_interval": None, "warning": "fewer than three independent seeds; descriptive only" if len(x) < 3 else "small-n bootstrap is descriptive, not strong significance evidence"}
    if len(x) >= 3:
        samples = np.random.default_rng(71).choice(x, size=(10000, len(x)), replace=True).mean(axis=1)
        result["bootstrap_mean_95_interval"] = np.quantile(samples, [.025, .975]).tolist()
    return result


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    if not seeds:
        raise ValueError("no paired seeds")
    delta = np.array([a[s]-b[s] for s in seeds])
    result = {"seeds": seeds, "difference_A_minus_B": describe(delta), "exact_sign_flip_p_two_sided": None}
    if 2 <= len(seeds) <= 16:
        observed = abs(float(delta.mean()))
        result["exact_sign_flip_p_two_sided"] = sum(abs(float((delta*signs).mean())) >= observed-1e-14
                                                   for signs in itertools.product([-1, 1], repeat=len(seeds)))/2**len(seeds)
    return result
