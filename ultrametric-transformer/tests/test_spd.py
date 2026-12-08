import pytest
import torch
from ultraopt.math.preconditioner import normalized_gains
from ultraopt.math.tree_projectors import TreeProjectors


@pytest.mark.parametrize("alpha,beta", [(.5, 0), (.5, .5), (1., 1.)])
def test_spd_trace_descent(alpha, beta):
    tree = TreeProjectors(range(8))
    gains, _ = normalized_gains([0., .1, 2., 5.], tree.ranks, alpha=alpha, beta=beta)
    M = sum(c*d for c, d in zip(gains, tree.explicit()))
    assert torch.linalg.eigvalsh(M).min() > 0
    assert abs(float(M.trace())-8) < 1e-12
    x = torch.randn(8, 3, dtype=torch.float64)
    assert float((x*(M@x)).sum()) > 0
    # Quadratic J(W)=||W||²/2, provably small enough eta.
    eta = 1/float(gains.max())
    assert (x-eta*M@x).square().sum() < x.square().sum()


def test_zero_and_tiny_scale():
    gains, flags = normalized_gains([0., 0.], [1, 1])
    assert flags["zero_second_moment"] and torch.equal(gains, torch.ones(2))
    torch.testing.assert_close(normalized_gains([1e-290, 2e-290], [1, 1])[0], normalized_gains([1., 2.], [1, 1])[0])
    with pytest.raises(ValueError):
        normalized_gains([float("inf")], [1])
    gains, _ = normalized_gains([0., 1e-320], [1, 1], rho=1e-320, alpha=1.)
    assert torch.isfinite(gains).all() and (gains > 0).all()


def test_zero_gradient_and_controls():
    from ultraopt.optim.ultra_sgd import UltrametricSGD
    from ultraopt.math.preconditioner import fit_operator, apply_operator
    tree = TreeProjectors(range(8))
    p = torch.nn.Parameter(torch.ones(8, 3))
    optimizer = UltrametricSGD([p], weight_decay=0.)
    p.grad = torch.zeros_like(p)
    optimizer.step()
    assert torch.equal(p, torch.ones_like(p))
    torch.manual_seed(7)
    G = torch.randn(8, 5, dtype=torch.float64)
    C = G@G.T/5
    for kind in ("hierarchical", "identity", "head_block", "diagonal", "diagonal_budget", "full"):
        state = fit_operator(C, tree, kind)
        M = apply_operator(torch.eye(8, dtype=torch.float64), tree, state)
        torch.testing.assert_close(M, M.T)
        assert torch.linalg.eigvalsh(M).min() > 0
        assert abs(float(M.trace())-8) < 1e-10
        assert torch.equal(apply_operator(torch.zeros_like(G), tree, state), torch.zeros_like(G))
