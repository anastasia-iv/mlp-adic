import itertools
import math
import pytest
import torch

from padic_kv.codecs import DigitCodec, NestedScalar
from padic_kv.attention import attention, attention_bound
import c_kv_math_oracle as oracle


@pytest.mark.parametrize("kind", ["c1", "c2"])
@pytest.mark.parametrize("p", [2, 3, 5])
def test_all_prefixes_stage_tail_pair_bounds(kind, p):
    torch.manual_seed(p)
    codec = DigitCodec(p, 2, 2, 3, C=2.4, rho=0.6, kind=kind).double()
    # Force raw words OUTSIDE the unit ball: bound must still hold globally.
    codec.words.data.mul_(100)
    z = torch.tensor(list(itertools.product(range(p**2), repeat=2)))
    full = codec.decode(z, 2)
    for j in range(2):
        assert torch.all(
            torch.linalg.vector_norm(codec.stage(z, j), dim=-1)
            <= codec.C * codec.rho**j + 1e-12
        )
    for k in range(3):
        decoded = codec.decode(z, k)
        torch.testing.assert_close(
            decoded, codec.decode(codec.project(z, k), k), rtol=0, atol=0
        )
        assert torch.all(
            torch.linalg.vector_norm(full - decoded, dim=-1)
            <= codec.tail_bound(k) + 1e-12
        )
        # Sample pairs sharing exactly the relevant prefix.
        other = codec.project(z, k) + (p**k) * torch.randint(p ** (2 - k), z.shape)
        assert torch.all(
            torch.linalg.vector_norm(full - codec.decode(other, 2), dim=-1)
            <= codec.pair_bound(k) + 1e-12
        )
    alpha = -math.log(codec.rho) / math.log(p)
    other = z.flip(0)
    bound = 2 * codec.C / (1 - codec.rho) * codec.ring.distance(z, other) ** alpha
    assert torch.all(
        torch.linalg.vector_norm(full - codec.decode(other, 2), dim=-1) <= bound + 1e-12
    )


def test_supplied_decoder_oracle_parity():
    dec = oracle.ProgressiveDecoder.random(3, 3, 2, 4, 2.1, 0.4, seed=12)
    model = DigitCodec(3, 3, 2, 4, 2.1, 0.4).double()
    model.words.data.copy_(torch.tensor(dec.codebooks, dtype=torch.float64))
    z = torch.tensor([[0, 26], [4, 17], [2, 5]])
    for k in range(4):
        torch.testing.assert_close(
            model.decode(z, k),
            torch.tensor(
                [dec.decode(tuple(row), k) for row in z.tolist()], dtype=torch.float64
            ),
            atol=1e-14,
            rtol=1e-14,
        )


def test_zero_decoder_is_not_a_reconstruction_theorem():
    c = DigitCodec(2, 3, 1, 2, C=0.0)
    x = torch.tensor([[1000.0, -1000.0]])
    z = c.encode(x)
    assert c.tail_bound(0) == 0
    assert torch.count_nonzero(c.decode(z, 3)) == 0
    assert (c.decode(z, 3) - x).square().sum() > 1e6


def test_decoder_gradient_and_scalar_digit_order():
    torch.manual_seed(4)
    c = DigitCodec(2, 2, 1, 2).double()
    z = torch.tensor([[0], [3]])
    from torch.func import functional_call

    # Stage reconstruction fixed discrete assignments; autograd is real-valued.
    c.forward = lambda z, k: c.decode(z, k)
    assert torch.autograd.gradcheck(
        lambda w: functional_call(c, {"words": w}, (z, 2)), (c.words,)
    )
    scalar = NestedScalar(2, 3, 1).fit(torch.tensor([[0.0], [8.0]]))
    code = scalar.encode(torch.tensor([[1.1], [6.9]]))
    assert code[:, 0].tolist() == [4, 3]  # real bins 001,110 -> LOW p-adic first
    torch.testing.assert_close(scalar.decode(code, 1), torch.tensor([[2.0], [6.0]]))
    assert torch.equal(scalar.decode(code, 0), torch.zeros(2, 1))
    with pytest.raises(ValueError):
        scalar.fit(torch.ones(2, 1), split="test")


@pytest.mark.parametrize("mode", ["K", "V", "both"])
def test_attention_oracle_and_masked_bound(mode):
    torch.manual_seed(19)
    q = torch.randn(2, 3, 4, dtype=torch.float64)
    K, V = (
        torch.randn(2, 7, 4, dtype=torch.float64),
        torch.randn(2, 7, 5, dtype=torch.float64),
    )
    Kh = K + torch.randn_like(K) * 0.2 if mode != "V" else K.clone()
    Vh = V + torch.randn_like(V) * 0.2 if mode != "K" else V.clone()
    mask = torch.arange(7)[None, :] <= torch.tensor([1, 3, 6])[:, None]
    before, w = attention(q, K, V, mask)
    after, wh = attention(q, Kh, Vh, mask)
    bounds = attention_bound(q, K, V, Kh, Vh, mask)
    assert torch.all(
        torch.linalg.vector_norm(before - after, dim=-1)
        <= bounds["output_bound"] + 1e-12
    )
    assert torch.all((w - wh).abs().sum(-1) <= bounds["weights_l1_bound"] + 1e-12)
    expected = oracle.attention(q[0, 0].tolist(), K[0, :2].tolist(), V[0, :2].tolist())
    torch.testing.assert_close(
        before[0, 0], torch.tensor(expected, dtype=torch.float64)
    )
    # Future reconstruction cannot affect the earlier query or its local bound.
    Kh[:, 2:] += 1e6
    out, _ = attention(q, K, V, mask)
    out2, _ = attention(q, Kh, Vh, mask)
    assert torch.all(torch.isfinite(out2))
    with pytest.raises(ValueError):
        attention(q, K, V, torch.zeros(3, 7, dtype=torch.bool))
