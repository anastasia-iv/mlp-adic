import torch
from .padic_addresses import depth


class TreeProjectors:
    def __init__(self, addresses, p=2):
        raw = torch.as_tensor(addresses)
        if raw.is_floating_point() and not torch.equal(raw, raw.long().to(raw)):
            raise ValueError("addresses must be integer-valued")
        self.addresses = torch.as_tensor(addresses, dtype=torch.long).detach().clone()
        self.m = self.addresses.numel()
        self.p, self.L = p, depth(self.m, p)
        if self.addresses.ndim != 1 or sorted(self.addresses.cpu().tolist()) != list(range(self.m)):
            raise ValueError("addresses must be a bijection 0..m-1")
        self.ranks = [1]+[p**k-p**(k-1) for k in range(1, self.L+1)]

    def project(self, x, k):
        if x.ndim != 2 or x.shape[0] != self.m or not 0 <= k <= self.L:
            raise ValueError("expected a row matrix and valid level")
        if k == self.L:
            return x
        groups = self.addresses.to(x.device) % self.p**k
        means = x.new_zeros((self.p**k, x.shape[1]))
        means.index_add_(0, groups, x)
        return means[groups]/(self.m//self.p**k)

    def details(self, x):
        previous = self.project(x, 0)
        result = [previous]
        for k in range(1, self.L+1):
            current = self.project(x, k)
            result.append(current-previous)
            previous = current
        return result

    def apply(self, x, coefficients):
        coefficients = torch.as_tensor(coefficients, dtype=x.dtype, device=x.device)
        if coefficients.shape != (self.L+1,) or not bool(torch.isfinite(coefficients).all()):
            raise ValueError("invalid band coefficients")
        return sum(c*d for c, d in zip(coefficients, self.details(x)))

    def explicit(self, dtype=torch.float64):
        identity = torch.eye(self.m, dtype=dtype, device=self.addresses.device)
        return self.details(identity)
