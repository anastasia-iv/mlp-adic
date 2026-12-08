from itertools import combinations
import math
import numpy as np


def rank_average(x):
    x = np.asarray(x)
    order = np.argsort(x, kind='stable')
    result = np.empty(len(x), dtype=float)
    k = 0
    while k < len(x):
        j = k+1
        while j < len(x) and x[order[j]] == x[order[k]]:
            j += 1
        result[order[k:j]] = (k+j-1)/2
        k = j
    return result


def spearman(x, y):
    x, y = rank_average(x), rank_average(y)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def mst(distance, valid=None):
    """Kruskal; equal weights tie-break lexicographically, reported as arbitrary."""
    valid = list(range(len(distance))) if valid is None else list(valid)
    parent = {i: i for i in valid}
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    edges = set()
    for _, i, j in sorted((float(distance[i, j]), i, j) for i, j in combinations(valid, 2)):
        a, b = root(i), root(j)
        if a != b:
            edges.add((i, j))
            parent[a] = b
    return edges


def pair_metrics(pred, gold, pairs=None):
    indices = np.triu_indices(len(pred), 1) if pairs is None else pairs
    a, b = np.asarray(pred)[indices], np.asarray(gold)[indices]
    if not len(a):
        return {'mse': None, 'mae': None, 'spearman': None, 'pairs': 0}
    return {'mse': float(np.mean((a-b)**2)), 'mae': float(np.mean(abs(a-b))),
            'spearman': spearman(a, b), 'pairs': len(a)}


def hierarchy_metrics(pred, gold, predicted_depth=None, gold_depth=None, L=None, max_triplets=2048, seed=0, depth_cap=None):
    result = pair_metrics(pred, gold)
    n = len(pred)
    all_count = math.comb(n, 3) if n >= 3 else 0
    if all_count <= max_triplets:
        triples = list(combinations(range(n), 3))
    else:
        rng = np.random.default_rng(seed)
        chosen = set()
        while len(chosen) < max_triplets:
            chosen.add(tuple(sorted(rng.choice(n, 3, replace=False))))
        triples = sorted(chosen)
    correct, resolved, stars, star_correct, strict_correct = 0, 0, 0, 0, 0
    for i, j, k in triples:
        a, b = np.array([pred[i,j], pred[i,k], pred[j,k]]), np.array([gold[i,j], gold[i,k], gold[j,k]])
        # Compare the closest pair on GOLD-RESOLVED triplets. Do not demand
        # Euclidean triangles have exactly tied largest edges (unfair to metrics
        # that are not ultrametric). Gold stars get a separate statistic.
        closest_a = set(np.flatnonzero(a == a.min()))
        closest_b = set(np.flatnonzero(b == b.min()))
        if len(closest_b) == 1:
            resolved += 1
            correct += closest_a == closest_b
        else:
            stars += 1
            star_correct += len(closest_a) == 3
        # Additional strict weak-order diagnostic includes exact ties.
        ra = np.sign(a[:, None]-a[None, :])
        rb = np.sign(b[:, None]-b[None, :])
        strict_correct += bool(np.array_equal(ra, rb))
    result.update(triplet_agreement=correct/resolved if resolved else None,
                  resolved_triplets=resolved, gold_star_triplets=stars,
                  star_agreement=star_correct/stars if stars else None,
                  strict_weak_order_agreement=strict_correct/len(triples) if triples else None,
                  triplets=len(triples), triplet_population=all_count)
    if predicted_depth is not None:
        idx = np.triu_indices(n, 1)
        cap = L if depth_cap is None else depth_cap
        # Collision means infinite true shared depth, observed only through the
        # fixed finite cap; all models and all primes use the SAME primary cap.
        result['depth_mae'] = float(np.mean(abs(np.clip(predicted_depth[idx],0,cap)-np.clip(gold_depth[idx],0,cap))))
        result['depth_cap'] = cap
        result['prefix_accuracy'] = {str(k): float(np.mean((predicted_depth[idx] >= k) == (gold_depth[idx] >= k)))
                                     for k in range(1, L+1)}
    return result


def aggregate_rows(rows):
    names = sorted({key for row in rows for key, value in row.items()
                    if value is None or isinstance(value, (float, int))})
    result = {}
    for name in names:
        values = [r[name] for r in rows if r.get(name) is not None and isinstance(r.get(name), (float, int))]
        result[name] = {'mean': float(np.mean(values)) if values else None,
                        'valid_sentences': len(values), 'skipped_sentences': len(rows)-len(values)}
    return result
