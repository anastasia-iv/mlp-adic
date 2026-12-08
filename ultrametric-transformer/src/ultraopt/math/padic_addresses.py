import math
import torch


def depth(m, p=2):
    if type(p) is not int or p < 2 or any(p % d == 0 for d in range(2, math.isqrt(p)+1)):
        raise ValueError("p must be prime")
    if type(m) is not int or m < 1:
        raise ValueError("m must be a positive prime power")
    n, level = m, 0
    while n > 1 and n % p == 0:
        n //= p
        level += 1
    if n != 1:
        raise ValueError(f"head dimension {m} is not a power of {p}; padding is forbidden")
    return level


def reverse_digits(i, p, length):
    result = 0
    for _ in range(length):
        result, i = result*p+i % p, i//p
    return result


def from_leaf_order(order, p=2):
    """Ordinary contiguous subtree prefixes -> least-significant p-adic digits.

    Result[row] is its address, NOT an index selecting/reordering the row.
    """
    raw = torch.as_tensor(order)
    if raw.is_floating_point() and not torch.equal(raw, raw.long().to(raw)):
        raise ValueError("leaf indices must be integer-valued")
    order = torch.as_tensor(order, dtype=torch.long, device="cpu")
    m, level = order.numel(), depth(order.numel(), p)
    if order.ndim != 1 or sorted(order.tolist()) != list(range(m)):
        raise ValueError("leaf order must be a permutation")
    addresses = torch.empty_like(order)
    for pos, row in enumerate(order.tolist()):
        addresses[row] = reverse_digits(pos, p, level)
    return addresses


def distance_matrix(addresses, p=2):
    a = torch.as_tensor(addresses, device="cpu").tolist()
    depth(len(a), p)
    if sorted(a) != list(range(len(a))):
        raise ValueError("addresses must be a permutation")
    out = torch.zeros((len(a), len(a)), dtype=torch.float64)
    for i in range(len(a)):
        for j in range(i):
            value, valuation = abs(a[i]-a[j]), 0
            while value % p == 0:
                value //= p
                valuation += 1
            out[i, j] = out[j, i] = p**(-valuation)
    return out
