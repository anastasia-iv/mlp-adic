"""Zero-fit, non-capacity-matched diagnostics; no training labels used."""

import math
import numpy as np
from b_probe.data.controls import rng_for
from b_probe.math.finite_ring import Ring


def fixed_distance(n,p,L,rho,method,seed,sample_id):
    ring = Ring(p,L)
    if method == 'random_addresses':
        codes = rng_for(seed,sample_id).integers(ring.q,size=n).tolist()
    elif method in ('balanced_contiguous','balanced_random'):
        depth = 0
        while p**depth < n:
            depth += 1
        if depth > L:
            raise ValueError('not enough distinct leaf capacity for fixed tree')
        # Most significant POSITION digits become least significant ADDRESS
        # digits: contiguous early prefixes, unlike native numeric position codes.
        codes = [ring.encode([(i//p**(depth-1-k))%p for k in range(depth)]+[0]*(L-depth)) for i in range(n)]
        if method == 'balanced_random':
            codes = rng_for(seed,sample_id).permutation(codes).tolist()
    else:
        raise ValueError('unknown fixed control')
    distances = np.array([[ring.distance(a,b,rho) for b in codes] for a in codes])
    depths = np.array([[ring.common_depth(a,b) for b in codes] for a in codes])
    return distances,depths
