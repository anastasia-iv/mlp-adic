"""Root depth zero; dependency vertices gain one separate terminal word leaf."""

from dataclasses import dataclass
from itertools import product
import numpy as np

from .finite_ring import Ring, integer


@dataclass
class Tree:
    parents: list[int]

    def __post_init__(self):
        self.parents = list(self.parents)
        n = len(self.parents)
        if not n or any(not integer(v) or v < -1 or v >= n for v in self.parents):
            raise ValueError("invalid parent indices")
        roots = [i for i, p in enumerate(self.parents) if p == -1]
        if len(roots) != 1:
            raise ValueError("tree must have exactly one root")
        self.root = roots[0]
        self.children = [[] for _ in self.parents]
        self.depths = [-1] * n
        self.depths[self.root] = 0
        for i, p in enumerate(self.parents):
            if p != -1:
                self.children[p].append(i)
        stack = [self.root]
        visited = set()
        while stack:
            node = stack.pop()
            if node in visited:
                raise ValueError("cycle")
            visited.add(node)
            for child in self.children[node]:
                self.depths[child] = self.depths[node] + 1
                stack.append(child)
        if len(visited) != n:
            raise ValueError("cycle or disconnected vertices")

    @property
    def leaves(self):
        return [i for i, c in enumerate(self.children) if not c]

    def lca(self, i, j):
        while self.depths[i] > self.depths[j]:
            i = self.parents[i]
        while self.depths[j] > self.depths[i]:
            j = self.parents[j]
        while i != j:
            i, j = self.parents[i], self.parents[j]
        return i

    def leaf_distances(self, rho=0.5):
        if not 0 < rho < 1:
            raise ValueError("invalid rho")
        leaves = self.leaves
        return np.array([[0. if i == j else rho**self.depths[self.lca(i, j)] for j in leaves] for i in leaves])

    def representability(self, ring: Ring):
        splits = [i for i, c in enumerate(self.children) if len(c) > 1]
        branching = max(map(len, self.children), default=0)
        deepest_split = max((self.depths[i] for i in splits), default=-1)
        return {"representable": branching <= ring.p and deepest_split < ring.L and len(self.leaves) <= ring.q,
                "max_branching": branching, "deepest_split": deepest_split,
                "leaves": len(self.leaves), "capacity": ring.q}

    def embed(self, ring: Ring):
        if not self.representability(ring)["representable"]:
            raise ValueError("not exactly representable at the original LCA levels")
        codes = {}
        stack = [(self.root, 0)]
        while stack:
            node, code = stack.pop()
            if not self.children[node]:
                codes[node] = code
            for digit, child in enumerate(self.children[node]):
                # Unary extensions beyond the last branching level need no new digit.
                stack.append((child, code + digit * ring.p**self.depths[node]))
        return [codes[i] for i in self.leaves]


def tree_to_targets(parents, rho=0.5):
    if not 0 < rho < 1:
        raise ValueError('rho must be in (0,1)')
    dependency = Tree(parents)
    n = len(parents)
    leafified = Tree(list(parents) + list(range(n)))
    lca = np.array([[leafified.depths[leafified.lca(n+i, n+j)] for j in range(n)] for i in range(n)])
    path = np.array([[dependency.depths[i] + dependency.depths[j] -
                      2 * dependency.depths[dependency.lca(i, j)] for j in range(n)] for i in range(n)])
    gold = np.where(np.eye(n, dtype=bool), 0., rho**lca)
    return {"graph_path": path, "lca_depth": lca, "cophenetic": gold,
            "pair_mask": np.triu(np.ones((n, n), dtype=bool), 1),
            "word_depth": np.array(dependency.depths), "leafified": leafified}


def exhaustive_ceiling(target, ring, max_assignments=100_000, rho=0.5):
    """Exact minimum hard-code MSE over ALL assignments (collisions included)."""
    target = np.asarray(target)
    n = len(target)
    if ring.q**n > max_assignments:
        raise ValueError("exhaustive oracle budget exceeded")
    pairs = list(zip(*np.triu_indices(n, 1)))
    if not pairs:
        raise ValueError("need two objects")
    best = float('inf')
    assignment = None
    for codes in product(range(ring.q), repeat=n):
        mse = sum((ring.distance(codes[i], codes[j], rho)-target[i, j])**2 for i, j in pairs)/len(pairs)
        if mse < best:
            best, assignment = mse, codes
    return {"minimum_mse": float(best), "codes": assignment, "assignments": ring.q**n}
