import torch


def compare_approximation(C_fit, C_eval, approximation, seed=0, probes=16):
    X = torch.randn((len(C_fit), probes), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    eps = 1e-30
    return {"fit_relative_frobenius": float((C_fit-approximation).norm()/C_fit.norm().clamp_min(eps)),
            "heldout_relative_frobenius": float((C_eval-approximation).norm()/C_eval.norm().clamp_min(eps)),
            "heldout_action_error": float(((C_eval-approximation)@X).norm()/(C_eval@X).norm().clamp_min(eps)),
            "zero_eval_moment": bool(C_eval.norm() == 0), "operator": "uncentered per-example row second moment"}


def compare(C_fit, C_eval, tree, seed=0, probes=16):
    details = tree.explicit()
    values = torch.stack([(D*C_fit).sum()/r for D, r in zip(details, tree.ranks)]).clamp_min(0)
    approximation = sum(v*D for v, D in zip(values, details))
    energies = values*torch.tensor(tree.ranks, dtype=values.dtype)
    return {"lambda": values.tolist(), "ranks": tree.ranks,
            "band_energy_fraction": (energies/energies.sum().clamp_min(1e-300)).tolist(),
            **compare_approximation(C_fit, C_eval, approximation, seed, probes)}
