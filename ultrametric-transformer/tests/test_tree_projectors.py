import pytest
import torch
from ultraopt.math.tree_projectors import TreeProjectors
from ultraopt.math.padic_addresses import distance_matrix


@pytest.mark.parametrize("m,p", [(8, 2), (128, 2), (9, 3)])
def test_orthogonal_resolution(m, p):
    tree = TreeProjectors(torch.randperm(m), p)
    I = torch.eye(m, dtype=torch.float64)
    for k in range(tree.L+1):
        P = tree.project(I, k)
        torch.testing.assert_close(P@P, P, atol=1e-12, rtol=0)
        torch.testing.assert_close(P.T, P, atol=1e-12, rtol=0)
    D = tree.explicit()
    torch.testing.assert_close(sum(D), I, atol=1e-12, rtol=0)
    for k, d in enumerate(D):
        assert round(float(d.trace())) == tree.ranks[k]
        torch.testing.assert_close(d@d, d, atol=1e-12, rtol=0)
        for j in range(k):
            assert (d@D[j]).norm() < 1e-12


def test_equivariance_and_ultrametric():
    addresses, perm = torch.randperm(8), torch.randperm(8)
    x = torch.randn(8, 3, dtype=torch.float64)
    coefficients = torch.tensor([1., 2., 3., 4.])
    tree = TreeProjectors(addresses)
    torch.testing.assert_close(TreeProjectors(addresses[perm]).apply(x[perm], coefficients), tree.apply(x, coefficients)[perm])
    distance = distance_matrix(addresses)
    for j in range(8):
        assert (distance <= torch.maximum(distance[:, j, None], distance[j, None, :])+1e-12).all()


@pytest.mark.parametrize("addresses,p", [([0, 1, 2], 2), ([0, 0, 2, 3], 2), (list(range(16)), 4)])
def test_invalid_addresses(addresses, p):
    with pytest.raises(ValueError):
        TreeProjectors(addresses, p)


def test_fractional_addresses_rejected():
    with pytest.raises(ValueError):
        TreeProjectors([0.1, 1.1, 2.1, 3.1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA agreement requires explicit GPU test run")
def test_cuda_cpu_agreement():
    tree = TreeProjectors(torch.randperm(128))
    G = torch.randn(128, 32, dtype=torch.float64)
    gains = torch.arange(1., 9., dtype=torch.float64)
    torch.testing.assert_close(tree.apply(G.cuda(), gains).cpu(), tree.apply(G, gains), atol=1e-10, rtol=1e-10)
