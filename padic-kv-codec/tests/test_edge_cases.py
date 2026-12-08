import pytest
import torch
from padic_kv.attention import attention, attention_bound
from padic_kv.codecs import NestedScalar
from padic_kv.artifacts import require_math, source_hash, write_json


def test_scalar_upper_endpoint_large_bin_count():
    # float32(q-1) rounds to q for large q: clamp INTEGER bins, not float32.
    c = NestedScalar(2, 30, 1).fit(torch.tensor([[0.0], [1.0]]))
    code = c.encode(torch.tensor([[1.0], [2.0]]))
    assert code[:, 0].tolist() == [2**30 - 1, 2**30 - 1]
    with pytest.raises(ValueError):
        NestedScalar(2, 60, 1)


@pytest.mark.parametrize("scale", [0.0, 1.0, 1e4])
def test_extreme_fixed_query_bound_and_future_mask(scale):
    q = torch.tensor([[scale, -scale]], dtype=torch.float64)
    K = torch.tensor([[1.0, -2.0], [-3.0, 4.0], [1e8, 1e8]], dtype=torch.float64)
    V = torch.tensor(
        [[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0], [1e9, 1e9, 1e9]], dtype=torch.float64
    )
    Kh = K + torch.tensor(
        [[0.001, -0.002], [0.002, 0.003], [1e8, -1e8]], dtype=torch.float64
    )
    Vh = V + torch.tensor(
        [[0.002, 0.001, -0.001], [-0.001, 0.002, 0.003], [1e8, 1e8, 1e8]],
        dtype=torch.float64,
    )
    mask = torch.tensor([[True, True, False]])
    a, w = attention(q, K, V, mask)
    b, wh = attention(q, Kh, Vh, mask)
    bounds = attention_bound(q, K, V, Kh, Vh, mask)
    assert (
        float(torch.linalg.vector_norm(a - b, dim=-1))
        <= float(bounds["output_bound"]) + 1e-10
    )
    assert float((w - wh).abs().sum()) <= float(bounds["weights_l1_bound"]) + 1e-10
    assert float(bounds["eps_K"]) < 0.01 and float(bounds["eps_V"]) < 0.01


def test_stale_and_cpu_certificate_fail_closed(tmp_path):
    path = tmp_path / "math.json"
    write_json(
        path,
        {"status": "passed", "source_hash": "stale", "torch": str(torch.__version__)},
    )
    with pytest.raises(ValueError, match="stale"):
        require_math(path)
    write_json(
        path,
        {
            "status": "passed",
            "source_hash": source_hash(),
            "torch": str(torch.__version__),
            "cuda_requested": False,
        },
    )
    with pytest.raises(ValueError, match="CUDA run requires"):
        require_math(path, "cuda:0")


def test_attention_rejects_bad_mask_and_arithmetic_overflow():
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="bool"):
        attention(x, x, x, torch.ones(1, 1))
    with pytest.raises(ValueError, match="overflow"):
        attention(x * 1e30, x * 1e30, x)
    with pytest.raises(ValueError, match="dimensions"):
        attention_bound(x, torch.ones(1, 3), x, torch.ones(1, 3), x)


def test_sealed_artifacts_reject_extra_or_missing_files(tmp_path):
    from padic_kv.artifacts import seal, verify

    write_json(tmp_path / "manifest.json", {"status": "unit"})
    seal(tmp_path)
    verify(tmp_path)
    write_json(tmp_path / "unsealed.json", {})
    with pytest.raises(ValueError, match="inventory"):
        verify(tmp_path)
