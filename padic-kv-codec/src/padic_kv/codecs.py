"""C0/C1/C2 and explicitly local residual-VQ baseline. No STE is necessary."""

import torch
from torch import nn
from .math import Ring, positive_int, tail_bound, pair_bound, check_bound
from .packing import pack, unpack, tensor_storage_bytes


class BaseCodec(nn.Module):
    @torch.no_grad()
    def encode_pack(self, x, k):
        return self.pack(self.encode(x), k)

    def decode_packet(self, payload):
        return self.decode(self.unpack(payload), payload.k)

    def project(self, z, k):
        return self.ring.project(z, k)

    def pack(self, z, k):
        return pack(z, self.ring, k)

    def unpack(self, payload, k=None):
        if (payload.p, payload.L, payload.m) != (self.ring.p, self.ring.L, self.m):
            raise ValueError("wrong codec for packed data")
        if k is not None and k != payload.k:
            raise ValueError("payload precision mismatch")
        return unpack(payload)

    def bytes_used(self, include_metadata=True):
        return tensor_storage_bytes(list(self.parameters()) + list(self.buffers()))


class NestedScalar(BaseCodec):
    """C0: real MOST-significant quantizer digits become p-adic LOW digits.

    Fixed train-only per-channel range, midpoint reconstructions at every level.
    D0=0. Clipping is measured, not claimed harmless. m=d.
    """

    def __init__(self, p, L, d):
        super().__init__()
        self.ring, self.m, self.d = Ring(p, L), d, d
        if not positive_int(d):
            raise ValueError("d>=1 required")
        if self.ring.q > 2**52:
            raise ValueError(
                "scalar bin arithmetic supports p**L<=2**52; exact integer packing has a wider domain"
            )
        self.register_buffer("low", torch.zeros(d))
        self.register_buffer("span", torch.ones(d))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, x, split="train"):
        if (
            split != "train"
            or x.ndim != 2
            or len(x) == 0
            or x.shape[-1] != self.d
            or not torch.isfinite(x).all()
        ):
            raise ValueError("fit requires finite [n,d] TRAIN data")
        self.low.copy_(x.min(0).values)
        self.span.copy_((x.max(0).values - self.low).clamp_min(1e-8))
        if not torch.isfinite(self.span).all():
            raise ValueError("scalar train range overflows buffer dtype")
        self.fitted.fill_(True)
        return self

    @torch.no_grad()
    def encode(self, x, **kwargs):
        if (
            not self.fitted.item()
            or x.shape[-1] != self.d
            or not torch.isfinite(x).all()
        ):
            raise ValueError("unfitted codec or invalid input")
        bin_index = (
            (
                ((x.double() - self.low.double()) / self.span.double()).clamp(0, 1)
                * self.ring.q
            )
            .floor()
            .long()
            .clamp(0, self.ring.q - 1)
        )
        return sum(
            ((bin_index // self.ring.p ** (self.ring.L - 1 - j)) % self.ring.p)
            * self.ring.p**j
            for j in range(self.ring.L)
        )

    def decode(self, z, k):
        self.ring.project(z, k)
        if z.shape[-1] != self.d:
            raise ValueError("wrong code dimension")
        if k == 0:
            return self.low.new_zeros((*z.shape[:-1], self.d))
        index = sum(
            ((z // self.ring.p**j) % self.ring.p) * self.ring.p ** (k - 1 - j)
            for j in range(k)
        )
        return self.low + self.span * (index.to(self.low.dtype) + 0.5) / self.ring.p**k


class DigitCodec(BaseCodec):
    """C1 bounded factorized; C2 prefix-conditioned convex combination.

    [L,m,p,d] entries normalized individually, then averaged over m. Thus the
    bound is GLOBAL over all prefixes, not a training-set regularizer. C2 uses
    the SAME table/parameter count; gamma=1/2 is a fixed conditioning ablation.
    Local RVQ instead uses unconstrained tables and has NO tail-bound claim.
    """

    def __init__(self, p, L, m, d, C=1.0, rho=0.5, kind="c1"):
        super().__init__()
        self.ring, self.m, self.d = Ring(p, L), m, d
        check_bound(C, rho, L, 0)
        if (
            not positive_int(m)
            or not positive_int(d)
            or kind not in ("c1", "c2", "residual_vq")
        ):
            raise ValueError("invalid dimensions/codec kind")
        self.C, self.rho, self.kind = float(C), float(rho), kind
        self.words = nn.Parameter(torch.randn(L, m, p, d) * 0.05)

    def table(self, j):
        words = self.words[j]
        if self.kind == "residual_vq":
            return words
        unit = words / torch.linalg.vector_norm(words, dim=-1, keepdim=True).clamp_min(
            1.0
        )
        return unit * (self.C * self.rho**j / self.m)

    def _choices(self, j, c, code):
        table = self.table(j)[c]
        if self.kind != "c2" or j == 0:
            return table.expand(*code.shape, self.ring.p, self.d)
        context = (
            sum((code // self.ring.p**t) % self.ring.p for t in range(j)) % self.ring.p
        )
        previous = table[context]
        return (table + 0.5 * previous.unsqueeze(-2)) / 1.5

    def stage(self, z, j):
        self.ring.check(z)
        if not isinstance(j, int) or not 0 <= j < self.ring.L or z.shape[-1] != self.m:
            raise ValueError("invalid stage/code dimension")
        total = self.words.new_zeros((*z.shape[:-1], self.d))
        for c in range(self.m):
            choices = self._choices(j, c, z[..., c])
            digit = (z[..., c] // self.ring.p**j) % self.ring.p
            total = total + choices.gather(
                -2, digit[..., None, None].expand(*digit.shape, 1, self.d)
            ).squeeze(-2)
        return total

    @torch.no_grad()
    def encode(self, x, **kwargs):
        if x.shape[-1] != self.d or not torch.isfinite(x).all():
            raise ValueError("invalid real input")
        code = torch.zeros((*x.shape[:-1], self.m), dtype=torch.long, device=x.device)
        residual = x.clone()
        # ONE sequential encoder produces z_L. Lower levels always project THIS
        # code; no independent E_k. Earlier decisions never see later digits.
        for j in range(self.ring.L):
            for c in range(self.m):
                choices = self._choices(j, c, code[..., c])
                digit = (residual.unsqueeze(-2) - choices).square().sum(-1).argmin(-1)
                code[..., c] += digit * self.ring.p**j
                residual -= choices.gather(
                    -2, digit[..., None, None].expand(*digit.shape, 1, self.d)
                ).squeeze(-2)
        return code

    def decode(self, z, k):
        self.ring.project(z, k)
        if z.shape[-1] != self.m:
            raise ValueError("wrong code dimension")
        out = self.words.new_zeros((*z.shape[:-1], self.d))
        for j in range(k):
            out = out + self.stage(z, j)
        return out

    def tail_bound(self, k):
        if self.kind == "residual_vq":
            raise ValueError("unbounded residual VQ has no C*rho**j theorem")
        return tail_bound(self.C, self.rho, self.ring.L, k)

    def pair_bound(self, k):
        if self.kind == "residual_vq":
            raise ValueError("unbounded residual VQ has no bounded-tail theorem")
        return pair_bound(self.C, self.rho, self.ring.L, k)


def make_codec(config, d):
    if config["kind"] == "pq":
        from .product import ProductQuantizer

        return ProductQuantizer(config["p"], config["L"], config["m"], d)
    if config["kind"].startswith("uniform"):
        from .uniform import UniformPerToken

        return UniformPerToken(int(config["kind"].removeprefix("uniform")), d)
    if config["kind"] == "c0":
        return NestedScalar(config["p"], config["L"], d)
    return DigitCodec(
        config["p"],
        config["L"],
        config["m"],
        d,
        config["C"],
        config["rho"],
        config["kind"],
    )
