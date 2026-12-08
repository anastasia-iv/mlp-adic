import pytest
import torch
from padic_kv.math import Ring
from padic_kv.packing import pack, unpack
from padic_kv.codecs import DigitCodec


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not requested/available; CPU pass is NOT GPU parity",
)
@pytest.mark.parametrize("p", [2, 3, 5])
def test_cuda_bitwise_cpu_bigint_format_and_decoder(p):
    from c_kv_math_oracle import pack_prefix

    ring = Ring(p, 4)
    z = torch.randint(ring.q, (7, 65), generator=torch.Generator().manual_seed(7))
    cuda = z.cuda()
    for k in range(5):
        a, b = pack(z, ring, k), pack(cuda, ring, k)
        assert torch.equal(a.data, b.data.cpu())
        for i, row in enumerate(z.tolist()):
            assert bytes(b.data[i].flatten().cpu().tolist()) == pack_prefix(
                row, p, 4, k
            )
        assert torch.equal(unpack(b).cpu(), ring.project(z, k))
    cpu = DigitCodec(p, 4, 65, 8, C=3.0, rho=0.5)
    gpu = DigitCodec(p, 4, 65, 8, C=3.0, rho=0.5).cuda()
    gpu.load_state_dict(cpu.state_dict())
    for k in range(5):
        torch.testing.assert_close(
            cpu.decode(z, k), gpu.decode(cuda, k).cpu(), atol=2e-6, rtol=1e-5
        )
