import numpy as np


def paired_bootstrap(left, right, metric, samples=2000, seed=0, unit='document'):
    """Rows keyed by sentence id; sample document clusters or whole sentences."""
    if unit not in ('document', 'sentence') or samples < 1:
        raise ValueError('invalid bootstrap protocol')
    a, b = {r['id']: r for r in left}, {r['id']: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
        raise ValueError('paired comparison requires identical unique sample IDs')
    units, skipped = {}, 0
    for key in sorted(a):
        if a[key]['document'] != b[key]['document']:
            raise ValueError('document identity mismatch')
        if a[key].get(metric) is None or b[key].get(metric) is None:
            skipped += 1
            continue
        cluster = a[key]['document'] if unit == 'document' else key
        units.setdefault(cluster, []).append(a[key][metric]-b[key][metric])
    if not units:
        raise ValueError('no valid paired metric observations')
    clusters = list(units.values())
    rng = np.random.default_rng(seed)
    draws = [np.mean([v for i in rng.integers(len(clusters), size=len(clusters)) for v in clusters[i]]) for _ in range(samples)]
    return {'difference_left_minus_right': float(np.mean([v for group in clusters for v in group])),
            'ci95': np.quantile(draws, [.025, .975]).tolist(), 'units': len(units), 'unit': unit,
            'paired_sentences': sum(map(len, clusters)), 'skipped': skipped, 'bootstrap_seed': seed, 'samples': samples}


def holm(pvalues):
    """Optional family-wise correction; not a post-hoc best-layer permission."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, previous = [0.]*len(order), 0.
    for k, i in enumerate(order):
        previous = max(previous, min(1., (len(order)-k)*pvalues[i]))
        adjusted[i] = previous
    return adjusted
