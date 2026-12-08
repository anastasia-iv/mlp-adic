import torch
import pytest
from ultraopt.optim.ultra_adamw import UltrametricAdamW


@pytest.mark.parametrize("decay", [0., .1])
def test_identity_parity(decay):
    torch.manual_seed(71)
    a = torch.nn.Parameter(torch.randn(8, 5))
    b = torch.nn.Parameter(a.detach().clone())
    custom = UltrametricAdamW([a], lr=.003, weight_decay=decay)
    ref = torch.optim.AdamW([b], lr=.003, weight_decay=decay, fused=False, foreach=False)
    custom.state[a]["row_operators"] = [{"start": 0, "stop": 8, "addresses": torch.arange(8), "p": 2,
                                        "operator": {"kind": "hierarchical", "gains": torch.ones(4)}}]
    for step in range(20):
        a.grad = torch.randn_like(a) if step != 4 else None
        b.grad = a.grad.clone() if a.grad is not None else None
        custom.step()
        ref.step()
        torch.testing.assert_close(a, b, atol=3e-7, rtol=3e-7)


def test_nonfinite_no_mutation():
    a = torch.nn.Parameter(torch.ones(8, 3))
    optimizer = UltrametricAdamW([a])
    a.grad = torch.full_like(a, float("nan"))
    with pytest.raises(ValueError):
        optimizer.step()
    assert torch.equal(a, torch.ones_like(a)) and not optimizer.state
