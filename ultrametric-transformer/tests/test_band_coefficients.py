import torch
import pytest
from ultraopt.math.tree_projectors import TreeProjectors
from ultraopt.math.band_statistics import BandStatistics
from ultraopt.diagnostics.row_moments import row_second_moment


def test_frobenius_optimum_and_streaming():
    torch.manual_seed(5)
    tree = TreeProjectors(torch.randperm(8))
    gradients = list(torch.randn(5, 8, 3, dtype=torch.float64))
    stats = BandStatistics(tree, 3)
    for g in gradients:
        stats.update(g)
    C = row_second_moment(gradients)
    D = tree.explicit()
    exact = torch.stack([(d*C).sum()/r for d, r in zip(D, tree.ranks)])
    torch.testing.assert_close(stats.coefficients(), exact, atol=1e-12, rtol=1e-12)
    approximation = sum(v*d for v, d in zip(exact, D))
    assert all(abs(float(((C-approximation)*d).sum())) < 1e-12 for d in D)
    assert not torch.allclose(C, gradients[0]@gradients[0].T/3)
    perturbation = torch.randn_like(exact)
    error_change = (C-sum(v*d for v, d in zip(exact+perturbation, D))).square().sum()-(C-approximation).square().sum()
    torch.testing.assert_close(error_change, (perturbation.square()*torch.tensor(tree.ranks)).sum())


def test_nonfinite_and_empty():
    stats = BandStatistics(TreeProjectors(range(8)), 3)
    with pytest.raises(ValueError):
        stats.coefficients()
    with pytest.raises(ValueError):
        stats.update(torch.full((8, 3), float("nan")))


def test_second_moment_not_batch_mean_outer_product():
    G = torch.randn(8, 3, dtype=torch.float64)
    C = row_second_moment([G, -G])
    torch.testing.assert_close(C, G@G.T/3)
    assert C.norm() > 0 and ((G-G)/2).norm() == 0
