from itertools import combinations
import numpy as np
from b_probe.stats.metrics import spearman


def euclidean(x):
    return np.linalg.norm(x[:, None]-x[None, :], axis=-1)


def cophenetic(distance, method='single'):
    """Reference agglomeration with deterministic tie-breaking (short sentences).

    single linkage is the minimax/subdominant ultrametric; average linkage is a
    sensitivity analysis. No SciPy dependency and no gold labels involved.
    """
    if method not in ('single', 'average'):
        raise ValueError('method must be preregistered single/average')
    n = len(distance)
    result = np.zeros_like(distance)
    clusters = [(i,) for i in range(n)]
    while len(clusters) > 1:
        candidates = []
        for i, j in combinations(range(len(clusters)), 2):
            values = distance[np.ix_(clusters[i], clusters[j])]
            candidates.append((float(values.min() if method == 'single' else values.mean()), i, j))
        height, i, j = min(candidates)
        a, b = clusters[i], clusters[j]
        result[np.ix_(a, b)] = height
        result[np.ix_(b, a)] = height
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [a+b]
    return result


def geometry_metrics(features, method='single', max_triplets=2048, seed=0):
    d = euclidean(features)
    n = len(d)
    rng = np.random.default_rng(seed)
    count = n*(n-1)*(n-2)//6
    if count <= max_triplets:
        triples = list(combinations(range(n), 3))
    else:
        chosen = set()
        while len(chosen) < max_triplets:
            chosen.add(tuple(sorted(rng.choice(n, 3, replace=False))))
        triples = sorted(chosen)
    defects, normalized = [], []
    for i, j, k in triples:
        edges = sorted((d[i,j], d[i,k], d[j,k]))
        defects.append(edges[2]-edges[1])
        normalized.append((edges[2]-edges[1])/edges[2] if edges[2] else 0.)
    u = cophenetic(d, method)
    idx = np.triu_indices(n, 1)
    raw, approx = d[idx], u[idx]
    denom = np.linalg.norm(raw)
    return {'defect_mean': float(np.mean(defects)) if defects else None,
            'normalized_defect_mean': float(np.mean(normalized)) if defects else None,
            'relative_cophenetic_error': float(np.linalg.norm(raw-approx)/denom) if denom else None,
            'cophenetic_spearman': spearman(raw, approx),
            'distance_cv': float(raw.std()/raw.mean()) if len(raw) and raw.mean() else None,
            'words': n, 'dimension': features.shape[1], 'triplets': len(triples), 'method': method}
