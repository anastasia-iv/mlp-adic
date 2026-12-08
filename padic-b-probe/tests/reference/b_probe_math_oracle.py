"""New independent reference, NOT the unavailable attachment named in the TZ.

Pure Python; distance by repeated integer divisibility, probabilities by exhaustive
code enumeration. No imports from b_probe, numpy or torch. Keep this independent
of production prefix products. Fractions permit an exact rational oracle.
"""

from fractions import Fraction
from itertools import product


def distance(a, b, p, L, rho=None):
    rho = Fraction(1, p) if rho is None else rho
    if a == b:
        return Fraction(0)
    delta, order = a-b, 0
    while delta % p == 0:
        delta //= p
        order += 1
    return rho**order


def enumerate_moments(left, right, p, L, target, rho=Fraction(1, 2)):
    first = second = loss = Fraction(0)
    prefixes = [Fraction(0) for _ in range(L+1)]
    for a, b in product(range(p**L), repeat=2):
        weight = Fraction(1)
        for k in range(L):
            weight *= left[k][(a//p**k) % p] * right[k][(b//p**k) % p]
        d = distance(a, b, p, L, rho)
        first += weight*d
        second += weight*d*d
        loss += weight*(d-target)**2
        for k in range(L+1):
            if (a-b) % (p**k) == 0:
                prefixes[k] += weight
    return prefixes, first, second, loss
