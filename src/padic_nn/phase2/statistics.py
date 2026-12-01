"""Paired raw-seed comparisons; exact sign-flip test and Holm correction.

Sign-flip validity requires exchangeability/symmetry of paired differences
under the null, not merely five runs. Report raw differences and this
assumption. Seeds, not individual examples, are the resampling units.
"""

import itertools
import random


def paired(a, b, seed=700, resamples=10000):
    if set(a) != set(b) or not a:
        raise ValueError("require identical nonempty pair IDs, never drop failed seeds")
    keys = sorted(a)
    differences = [a[k]-b[k] for k in keys]
    mean = sum(differences)/len(keys)
    rng = random.Random(seed)
    bootstrap = sorted(sum(rng.choice(differences) for _ in keys)/len(keys) for _ in range(resamples))
    if len(keys) <= 16:
        totals = [abs(sum(d*s for d, s in zip(differences, signs))/len(keys))
                  for signs in itertools.product((-1, 1), repeat=len(keys))]
        pvalue = sum(v >= abs(mean)-1e-15 for v in totals)/len(totals)
        method = "exact two-sided paired sign-flip"
    else:
        hits = sum(abs(sum(d*rng.choice((-1, 1)) for d in differences)/len(keys)) >= abs(mean)-1e-15
                   for _ in range(resamples))
        pvalue = (hits+1)/(resamples+1)
        method = "Monte Carlo paired sign-flip with +1 correction"
    return {"pair_ids": keys, "a": [a[k] for k in keys], "b": [b[k] for k in keys],
            "differences": differences, "mean_difference": mean,
            "bootstrap_percentile_95": [bootstrap[int(.025*resamples)], bootstrap[min(resamples-1, int(.975*resamples))]],
            "p_value": pvalue, "test": method, "N_pairs": len(keys),
            "warning": "sign-flip assumes exchangeability/symmetry; five pairs give coarse p-values and unstable bootstrap CI"}


def holm(pvalues):
    n, running, adjusted = len(pvalues), 0.0, [None]*len(pvalues)
    for rank, j in enumerate(sorted(range(n), key=lambda i: pvalues[i])):
        running = max(running, min(1, (n-rank)*pvalues[j]))
        adjusted[j] = running
    return adjusted
