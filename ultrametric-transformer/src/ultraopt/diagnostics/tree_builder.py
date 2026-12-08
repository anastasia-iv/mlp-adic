import torch
from ..math.padic_addresses import depth, from_leaf_order


def balanced_gradient_tree(C, p=2, seed=0):
    """Balanced spectral partition of calibration-only cosine similarities.

    CPU float64, ascending score then row index; sign fixed by largest component.
    Numerically degenerate top eigenspaces use a seeded ordering, not an
    undocumented LAPACK eigenvector choice. No padding or unequal groups.
    """
    C = C.detach().cpu().double()
    depth(C.shape[0], p)
    generator = torch.Generator().manual_seed(seed)
    def recurse(indices):
        if len(indices) == 1:
            return indices
        block = C[indices][:, indices]
        scales = block.diag().clamp_min(0).sqrt()
        sim = block/(scales[:, None]*scales[None, :]).clamp_min(1e-300)
        centering = torch.eye(len(indices), dtype=torch.float64)-1/len(indices)
        values, vectors = torch.linalg.eigh(centering@sim@centering)
        if len(indices) > 1 and values[-1]-values[-2] <= 1e-10*max(1., float(values.abs().max())):
            order = torch.randperm(len(indices), generator=generator).tolist()
            ordered = [indices[j] for j in order]
        else:
            score = vectors[:, -1]
            if score[score.abs().argmax()] < 0:
                score = -score
            ordered = [indices[j] for j in sorted(range(len(indices)), key=lambda j: (float(score[j]), indices[j]))]
        size = len(indices)//p
        return sum((recurse(ordered[j*size:(j+1)*size]) for j in range(p)), [])
    return from_leaf_order(recurse(list(range(C.shape[0]))), p)


def make_tree(kind, m, p=2, seed=0, C=None):
    depth(m, p)
    if kind == "balanced_gradient_tree":
        if C is None:
            raise ValueError("learned tree requires calibration-only second moment")
        return balanced_gradient_tree(C, p, seed)
    if kind == "natural_rope":
        if p != 2 or m % 2:
            raise ValueError("verified split-half RoPE address mapping is binary only")
        return from_leaf_order([j for i in range(m//2) for j in (i, i+m//2)], p)
    if kind == "random_tree":
        order = torch.randperm(m, generator=torch.Generator().manual_seed(seed))
        return from_leaf_order(order, p)
    if kind in {"contiguous_haar_tree", "identity", "diagonal", "diagonal_budget", "head_block", "full"}:
        return from_leaf_order(range(m), p)
    raise ValueError(f"unknown tree {kind}")
