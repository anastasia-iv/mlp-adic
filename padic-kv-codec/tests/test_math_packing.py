import itertools
from pathlib import Path
import hashlib
import pytest
import torch

from padic_kv.math import Ring
from padic_kv.packing import pack, unpack, PackedCodes
import c_kv_math_oracle as oracle


def test_original_oracles_unchanged():
    root = Path(__file__).parent / "reference"
    for name, expected in [
        (
            "c_kv_math_oracle.py",
            "c76c00a8da865c81250eac5cd14831a8d74f5844393a6ff45cca88f6dcb77a98",
        ),
        (
            "test_c_kv_math_oracle.py",
            "8886063c03dfd632fab5d55d7a3d56f19077e427b7adae70a1cacda127cd7a19",
        ),
    ]:
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("p,L,m", [(2, 2, 2), (3, 2, 1), (5, 1, 1)])
def test_exhaustive_vector_geometry(p, L, m):
    ring = Ring(p, L)
    codes = torch.tensor(list(itertools.product(range(ring.q), repeat=m)))
    a, b = (
        codes[:, None, :].expand(-1, len(codes), -1),
        codes[None, :, :].expand(len(codes), -1, -1),
    )
    d = ring.distance(a, b)
    assert torch.all(d.diag() == 0)
    torch.testing.assert_close(d, d.T)
    for c in range(len(codes)):
        assert torch.all(d <= torch.maximum(d[:, c, None], d[c, None, :]))
    for k in range(L + 1):
        for j in range(k + 1):
            assert torch.equal(
                ring.project(ring.project(codes, k), j), ring.project(codes, j)
            )


@pytest.mark.parametrize("p", [2, 3, 5])
@pytest.mark.parametrize("L", [2, 4, 8])
@pytest.mark.parametrize("m", [1, 3, 8, 17, 65])
def test_exact_plane_bytes_and_prefix(p, L, m):
    ring = Ring(p, L)
    generator = torch.Generator().manual_seed(p + L + m)
    z = torch.randint(ring.q, (2, 3, m), generator=generator)
    full = pack(z, ring, L)
    assert full.data.shape == (2, 3, L, oracle.plane_bytes(p, m))
    for k in range(L + 1):
        packet = pack(z, ring, k)
        assert torch.equal(packet.data, full.data[..., :k, :])
        assert torch.equal(unpack(packet), ring.project(z, k))
        assert torch.equal(unpack(full.prefix(k)), ring.project(z, k))
        for b, t in ((0, 0), (1, 2)):
            expected = oracle.pack_prefix(tuple(z[b, t].tolist()), p, L, k)
            assert bytes(packet.data[b, t].flatten().tolist()) == expected
    truncated = full.prefix(1)
    assert truncated.data.untyped_storage().nbytes() == truncated.data.numel()


def test_invalid_parameters_and_corrupt_packing():
    for p, L in ((4, 2), (1, 2), (True, 2), (3, 0), (2, 64)):
        with pytest.raises(ValueError):
            Ring(p, L)
    with pytest.raises(ValueError):
        Ring(2, 2).project(torch.tensor([1]), True)
    with pytest.raises(ValueError):
        unpack(PackedCodes(torch.tensor([[255]], dtype=torch.uint8), 3, 2, 2, 1))
    with pytest.raises(ValueError):
        pack(torch.tensor([-1]), Ring(2, 2), 1)
