import torch


def test_same_delta_different_factor_adam_update():
    torch.manual_seed(7)
    A, B = torch.randn(3, 5), torch.randn(8, 3)
    S = torch.tensor([[2., .3, 0.], [0., .5, .2], [0., 0., 1.5]])
    A2, B2 = torch.linalg.solve(S, A), B@S
    torch.testing.assert_close(B@A, B2@A2)
    params1 = [torch.nn.Parameter(x.clone()) for x in (A, B)]
    params2 = [torch.nn.Parameter(x.clone()) for x in (A2, B2)]
    target = torch.randn(8, 5)
    for pair in (params1, params2):
        optimizer = torch.optim.AdamW(pair, lr=.01, weight_decay=0., foreach=False)
        (pair[1]@pair[0]-target).square().sum().backward()
        optimizer.step()
    assert not torch.allclose(params1[1]@params1[0], params2[1]@params2[0], atol=1e-5)
