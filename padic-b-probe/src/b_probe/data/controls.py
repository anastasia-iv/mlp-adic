"""Stable controls never fit vocabulary, normalization or codebooks on test."""

from collections import Counter
import numpy as np
from b_probe.artifacts import digest
from b_probe.math.finite_ring import Ring


def rng_for(seed, key):
    return np.random.default_rng(int(digest([seed, key])[:16], 16))


def position_features(n):
    i = np.arange(n, dtype=float)
    return np.stack((i/max(n-1, 1), np.full(n, np.log1p(n)), np.sin(i), np.cos(i)), -1)


class TypeControl:
    def __init__(self, train_records, p, L, seed):
        self.ring, self.seed = Ring(p, L), seed
        self.frequency = Counter(w.lower() for r in train_records for w in r['forms'])
        self.lemmas = {w.lower() for r in train_records for w in r.get('lemmas',r['forms'])}
        self.codes = {w: int(rng_for(seed, w).integers(self.ring.q)) for w in sorted(self.frequency)}

    def labels(self, forms):
        # A fixed OOV class; NOT a new test-vocabulary-dependent pseudo-label map.
        return [self.codes.get(w.lower(), 0) for w in forms]

    def features(self, forms, width):
        # Frozen random word-type table; unseen types all get the same OOV vector.
        return np.stack([rng_for(self.seed, w.lower() if w.lower() in self.codes else '<OOV>').standard_normal(width)
                         for w in forms])


def transform_features(features, record, mode, seed, type_control):
    n, d = features.shape
    rng = rng_for(seed, record['id'])
    if mode == 'hidden':
        return features
    if mode == 'position':
        return position_features(n)
    if mode == 'length':
        return np.full((n, 1), np.log1p(n))
    if mode == 'random':
        return rng.standard_normal((n, d))
    if mode == 'shuffle':
        return features[rng.permutation(n)]
    if mode == 'word_identity':
        return type_control.features(record['forms'], d)
    if mode == 'frequency':
        return np.array([[np.log1p(type_control.frequency.get(w.lower(), 0))] for w in record['forms']])
    raise ValueError(f'unknown representation control {mode}')


def control_targets(targets, record, mode, seed, type_control, rho):
    if mode == 'gold':
        return targets
    n = len(record['forms'])
    if mode in ('label_permutation', 'shape_tree'):
        # Relabel vertices of the same tree, preserving degree distribution/shape.
        order = rng_for(seed, record['id']+'labels').permutation(n)
        return targets[np.ix_(order, order)]
    if mode == 'word_type':
        codes = type_control.labels(record['forms'])
        return np.array([[type_control.ring.distance(a, b, rho) for b in codes] for a in codes])
    raise ValueError(f'unknown label control {mode}')
