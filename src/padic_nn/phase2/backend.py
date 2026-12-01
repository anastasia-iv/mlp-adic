"""Guarded exact modular kernels. No floating-point arithmetic in native paths.

Public boundaries normalize signed integer representatives; internal layers
are canonical. The fast path is optional Triton INT8 -> INT32. The fallback
uses bounded INT64 reductions, NOT integer CUDA matmul (not portable).
"""

import torch

I32 = 2**31-1
I64 = 2**63-1


def pack_int8(x, q):
    """Signed byte storage congruent to any signed integer representatives."""
    bounds(q, 1, "triton")
    if x.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("INT8 packing requires integer residues")
    x = x.to(torch.int64).remainder(q)
    return torch.where(x > (q-1)//2, x-q, x).to(torch.int8).contiguous()


def bounds(q, k, mode):
    if not isinstance(q, int) or not 2 <= q <= 2**31:
        raise ValueError("supported modulus is 2 <= q <= 2^31")
    if k < 1:
        raise ValueError("positive reduction dimension required")
    if mode == "triton":
        if q > 256:
            raise ValueError("INT8 path requires q <= 256")
        bound = k * (q//2)**2
        if bound > I32:
            raise OverflowError("signed INT8 dot can overflow INT32")
        return {"dot_bound": bound, "accumulator": "int32", "bias": "after modular reduction in int64"}
    if mode != "safe":
        raise ValueError("backend must be safe or triton")
    # q <= 2^31 gives (q-1)^2 + (q-1) < 2^63. Reduce
    # every chunk before adding to a canonical accumulator.
    chunk = min(k, 32, (I64-(q-1)) // (q-1)**2)
    if chunk < 1:
        raise OverflowError("no safe INT64 reduction chunk")
    return {"chunk": chunk, "dot_bound": chunk*(q-1)**2,
            "accumulator": "int64", "bias": "after modular reduction in int64"}


class ExactBackend:
    def __init__(self, q, mode="safe"):
        bounds(q, 1, mode)
        self.q, self.mode = q, mode

    def canonical(self, x):
        if x.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("native operands must be signed integer tensors")
        return x.to(torch.int64).remainder(self.q)

    def add(self, a, b):
        return (a+b).remainder(self.q)

    def mul(self, a, b):
        return (a*b).remainder(self.q)

    def affine(self, x, w, b):
        """x[C,B,K], w[C,O,K], b[C,O], all canonical INT64.

        Internal trusted API: canonical inputs are guaranteed by model entry
        and reduction after each operation, avoiding per-layer GPU syncs.
        """
        if x.ndim != 3 or w.ndim != 3 or b.shape != w.shape[:2]:
            raise ValueError("expected x[C,B,K], w[C,O,K], b[C,O]")
        if x.shape[0] != w.shape[0] or x.shape[2] != w.shape[2]:
            raise ValueError("incompatible candidate/inner dimensions")
        if any(t.dtype != torch.int64 or t.device != x.device for t in (x, w, b)):
            raise TypeError("internal affine requires colocated canonical int64 tensors")
        proof = bounds(self.q, x.shape[-1], self.mode)
        if self.mode == "triton":
            if x.device.type != "cuda":
                raise ValueError("Triton backend requires CUDA; no silent fallback")
            from .triton_int8 import dot
            out = dot(x, w, self.q)
        elif x.device.type == "cpu" and x.shape[-1]*(self.q-1)**2 <= I64:
            out = torch.bmm(x, w.transpose(1, 2)).remainder(self.q)
        else:
            # B/O tiling bounds temporary storage even for large candidate sets.
            out = torch.zeros((*x.shape[:2], w.shape[1]), dtype=torch.int64, device=x.device)
            for row in range(0, x.shape[1], 128):
                for col in range(0, w.shape[1], 16):
                    tile = out[:, row:row+128, col:col+16]
                    for start in range(0, x.shape[-1], proof["chunk"]):
                        a = x[:, row:row+128, start:start+proof["chunk"]]
                        v = w[:, col:col+16, start:start+proof["chunk"]]
                        partial = (a[:, :, None, :] * v[:, None, :, :]).sum(-1).remainder(self.q)
                        tile.copy_(self.add(tile, partial))
        return self.add(out, b[:, None, :])

    def public_affine(self, x, w, b):
        return self.affine(*(self.canonical(t) for t in (x, w, b)))
