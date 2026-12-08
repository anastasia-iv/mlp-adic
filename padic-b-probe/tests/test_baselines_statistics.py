import numpy as np
import pytest
import torch
from b_probe.baselines.models import build_probe, poincare_distance, expmap0
from b_probe.training.config import validate_config
from b_probe.stats.metrics import spearman, hierarchy_metrics, mst
from b_probe.stats.bootstrap import paired_bootstrap, holm
from b_probe.diagnostics.geometry import cophenetic, geometry_metrics
from b_probe.baselines.fixed import fixed_distance


def test_parameter_matching_and_tree_identity():
    models = []
    for kind in ('padic','ordinary_tree','euclidean','poincare','mlp'):
        torch.manual_seed(1)
        models.append(build_probe(validate_config({'probe':kind,'p':3,'L':5}),24))
    assert len({sum(p.numel() for p in m.parameters()) for m in models}) == 1
    x = torch.randn(1,4,24)
    torch.testing.assert_close(models[0](x),models[1](x),rtol=0,atol=0)
    z = expmap0(torch.tensor([[0.,0.],[.2,0.]],dtype=torch.float64,requires_grad=True))
    torch.testing.assert_close(poincare_distance(z[0],z[1]),torch.tensor(.4,dtype=torch.float64))
    assert torch.autograd.gradcheck(lambda v: poincare_distance(expmap0(v)[0],expmap0(v)[1]),
                                    (torch.tensor([[.1,.2],[.4,.5]],dtype=torch.float64,requires_grad=True),))


def test_hewitt_manning_separate_tasks():
    with pytest.raises(ValueError):
        validate_config({'probe':'hewitt_manning'})
    with pytest.raises(ValueError):
        validate_config({'task':'graph_path'})
    c = validate_config({'probe':'hewitt_manning','task':'graph_path','primary':'mse'})
    model = build_probe(c,3).double()
    model.proj.data.zero_()
    model.proj.data[:3,:3] = torch.eye(3)
    x = torch.tensor([[0.,0.,0.],[1.,1.,0.]],dtype=torch.float64)
    assert model.distances(model(x),torch.tensor([0]),torch.tensor([1])).item() == 2.


def test_ties_metrics_bootstrap_and_cluster_diagnostics():
    assert spearman([1,1,1],[1,2,3]) is None
    assert spearman([1,2,2],[3,4,4]) == pytest.approx(1.)
    gold = np.array([[0,1,1],[1,0,.5],[1,.5,0.]])
    assert hierarchy_metrics(gold,gold)['triplet_agreement'] == 1.
    assert hierarchy_metrics(np.ones((3,3))-np.eye(3),gold)['triplet_agreement'] == 0.
    continuous = np.array([[0,.9,1.],[.9,0,.4],[1.,.4,0.]])
    assert hierarchy_metrics(continuous,gold)['triplet_agreement'] == 1.
    d = np.array([[0,1,3],[1,0,2],[3,2,0.]])
    u = cophenetic(d)
    assert u[0,2] == 2 and np.all(u <= d)
    assert len(mst(d)) == 2
    assert geometry_metrics(np.array([[0.],[1.],[2.]]))['defect_mean'] == 1.
    left = [{'id':str(i),'document':str(i//2),'mse':i+.5} for i in range(6)]
    right = [{'id':str(i),'document':str(i//2),'mse':i} for i in range(6)]
    report = paired_bootstrap(left,right,'mse',samples=100,seed=5)
    assert report['ci95'] == [.5,.5]
    assert report['units'] == 3
    with pytest.raises(ValueError):
        paired_bootstrap(left,right[:-1],'mse')
    assert holm([.01,.04,.03]) == pytest.approx([.03,.06,.06])


def test_fixed_contiguous_prefix_and_random_reproducibility():
    pred,_ = fixed_distance(4,2,3,.5,'balanced_contiguous',0,'sample')
    assert pred[0,1] == .5 and pred[0,2] == 1.
    a,_ = fixed_distance(5,2,3,.5,'random_addresses',0,'sample')
    b,_ = fixed_distance(5,2,3,.5,'random_addresses',0,'sample')
    np.testing.assert_array_equal(a,b)


def test_poincare_expmap_jacobian_at_origin():
    origin = torch.zeros(2,dtype=torch.float64,requires_grad=True)
    jacobian = torch.autograd.functional.jacobian(expmap0,origin)
    torch.testing.assert_close(jacobian,torch.eye(2,dtype=torch.float64))
    assert torch.autograd.gradcheck(expmap0,(origin,))
