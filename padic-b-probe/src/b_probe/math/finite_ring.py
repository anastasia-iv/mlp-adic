from dataclasses import dataclass
from numbers import Integral
from math import isqrt


def integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


@dataclass(frozen=True)
class Ring:
    p: int
    L: int

    def __post_init__(self):
        if not integer(self.p) or self.p < 2 or any(self.p % d == 0 for d in range(2, isqrt(self.p) + 1)):
            raise ValueError("p must be prime")
        if not integer(self.L) or self.L < 1:
            raise ValueError("L must be a positive integer")
        object.__setattr__(self,'p',int(self.p))
        object.__setattr__(self,'L',int(self.L))

    @property
    def q(self):
        return self.p ** self.L

    def check(self, a):
        if not integer(a) or not 0 <= a < self.q:
            raise ValueError("address must be a canonical integer in [0,p**L)")
        return int(a)

    def digits(self, a):
        a = self.check(a)
        return tuple((a // self.p**k) % self.p for k in range(self.L))

    def encode(self, digits):
        digits = tuple(digits)
        if len(digits) != self.L or any(not integer(d) or not 0 <= d < self.p for d in digits):
            raise ValueError("expected L digits in [0,p)")
        return sum(int(d) * self.p**k for k, d in enumerate(digits))

    def common_depth(self, a, b):
        """Truncated valuation; equality has depth L, NOT distance p**(-L)."""
        delta = (self.check(a) - self.check(b)) % self.q
        if delta == 0:
            return self.L
        k = 0
        while delta % self.p == 0:
            delta //= self.p
            k += 1
        return k

    def distance(self, a, b, rho=None):
        rho = 1 / self.p if rho is None else rho
        if not 0 < rho < 1:
            raise ValueError("rho must lie strictly between zero and one")
        k = self.common_depth(a, b)
        return 0.0 if a == b else rho**k
