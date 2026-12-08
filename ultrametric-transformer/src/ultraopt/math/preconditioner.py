import torch
import math


def normalized_gains(lambdas, ranks, rho=.1, alpha=.5, beta=1.):
    values = torch.as_tensor(lambdas, dtype=torch.float64)
    ranks = torch.as_tensor(ranks, dtype=torch.float64)
    if values.ndim != 1 or not values.numel() or values.shape != ranks.shape or not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(ranks).all()) or bool((values < 0).any()):
        raise ValueError("finite nonnegative eigenvalues required")
    if not math.isfinite(rho) or rho <= 0 or alpha not in (.5, 1.) or not 0 <= beta <= 1 or bool((ranks <= 0).any()):
        raise ValueError("rho>0, alpha in {.5,1}, beta in [0,1] required")
    maximum = values.max()
    if maximum == 0:
        return torch.ones_like(values), {"zero_second_moment": True}
    # Work in relative units: the global mean scale cancels in trace normalization.
    # This avoids overflow/underflow for tiny but nonzero moments.
    scaled = values/maximum
    relative_mean = (scaled*ranks).sum()/ranks.sum()
    mean = maximum*relative_mean
    log_raw = -alpha*(scaled/relative_mean+rho).log()
    raw = (log_raw-log_raw.max()).exp()  # scale cancels, including rho near FP64 limits
    gain = (1-beta)+beta*raw/((raw*ranks).sum()/ranks.sum())
    if not bool(torch.isfinite(gain).all()) or not bool((gain > 0).all()):
        raise ValueError("positive finite gains not representable: increase rho or reduce beta")
    return gain, {"zero_second_moment": False, "lambda_bar": float(mean)}


def fit_operator(C, tree, kind="hierarchical", rho=.1, alpha=.5, beta=1.):
    """Dense representation ONLY for full diagnostic baseline, O(m^3)."""
    C = C.detach().to(device="cpu", dtype=torch.float64)
    if C.shape != (tree.m, tree.m) or not bool(torch.isfinite(C).all()):
        raise ValueError("invalid row second moment")
    if not torch.allclose(C, C.T, atol=1e-10, rtol=1e-8):
        raise ValueError("second moment must be symmetric")
    if kind == "identity":
        return {"kind": kind, "gains": torch.ones(tree.L+1), "zero_second_moment": float(C.trace()) == 0}
    if kind == "hierarchical":
        details = tree.explicit()
        values = torch.stack([(D*C).sum()/r for D, r in zip(details, tree.ranks)]).clamp_min(0)
        gains, flags = normalized_gains(values, tree.ranks, rho, alpha, beta)
        return {"kind": kind, "gains": gains, "lambda": values, **flags}
    if kind == "head_block":
        # A scalar per head normalized to trace/m is EXACTLY identity.
        return {"kind": "identity", "gains": torch.ones(tree.L+1), "note": "per-head trace-normalized scalar degenerates to identity"}
    if kind in {"diagonal", "diagonal_budget"}:
        diagonal = C.diag().clamp_min(0)
        if kind == "diagonal_budget":
            groups = torch.tensor_split(torch.arange(tree.m), tree.L+1)
            values = torch.stack([diagonal[g].mean() for g in groups])
            gains, flags = normalized_gains(values, [len(g) for g in groups], rho, alpha, beta)
            output = torch.empty(tree.m, dtype=torch.float64)
            for group, gain in zip(groups, gains):
                output[group] = gain
        else:
            output, flags = normalized_gains(diagonal, torch.ones(tree.m), rho, alpha, beta)
        return {"kind": "diagonal", "diagonal": output, **flags}
    if kind == "full":
        eigenvalues, vectors = torch.linalg.eigh(C)
        if eigenvalues.min() < -1e-9*max(float(C.norm()), 1e-30):
            raise ValueError("second moment is not PSD")
        gains, flags = normalized_gains(eigenvalues.clamp_min(0), torch.ones(tree.m), rho, alpha, beta)
        return {"kind": "full", "matrix": (vectors*gains)@vectors.T, **flags}
    raise ValueError(f"unsupported operator {kind}")


def apply_operator(x, tree, state):
    kind = state["kind"]
    if kind == "identity":
        return x
    if kind == "hierarchical":
        return tree.apply(x, state["gains"])
    if kind == "diagonal":
        return state["diagonal"].to(x)[:, None]*x
    if kind == "full":
        return state["matrix"].to(x)@x
    raise ValueError("unknown serialized operator")
