import pytest
import torch
from b_probe.math.expected_distance import all_pairs, soft_prefix_loss


@pytest.mark.parametrize('p', [2,3,5])
def test_logits_gradcheck(p):
    torch.manual_seed(p)
    logits = torch.randn(1,3,2,p,dtype=torch.float64,requires_grad=True)
    target = torch.tensor([.3,.5,1.],dtype=torch.float64)
    def function(x):
        return soft_prefix_loss(x.softmax(-1),all_pairs([3]),target)['loss']
    assert torch.autograd.gradcheck(function,(logits,),eps=1e-6,atol=1e-6,rtol=1e-4)


def test_fp32_fp64_parity_and_padding_gradient():
    torch.manual_seed(31)
    logits = torch.randn(2,5,3,3,dtype=torch.float64,requires_grad=True)
    pairs = all_pairs([2,3])
    target = torch.full((len(pairs),),.4,dtype=torch.float64)
    loss64 = soft_prefix_loss(logits.softmax(-1),pairs,target)['loss']
    grad64, = torch.autograd.grad(loss64,logits)
    x32 = logits.detach().float().requires_grad_()
    loss32 = soft_prefix_loss(x32.softmax(-1),pairs,target.float())['loss']
    grad32, = torch.autograd.grad(loss32,x32)
    torch.testing.assert_close(loss32.double(),loss64,atol=1e-7,rtol=1e-6)
    torch.testing.assert_close(grad32.double(),grad64,atol=1e-7,rtol=1e-5)
    assert torch.count_nonzero(grad64[0,2:]) == 0
    assert torch.count_nonzero(grad64[1,3:]) == 0
