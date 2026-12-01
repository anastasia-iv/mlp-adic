"""Loaded only on explicit CUDA use; INT8 signed dot, INT32 accumulator."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dot(X, W, Y, B: tl.constexpr, O: tl.constexpr, K: tl.constexpr,
         Q: tl.constexpr, BM: tl.constexpr = 32, BN: tl.constexpr = 32,
         BK: tl.constexpr = 32):
    c = tl.program_id(0).to(tl.int64)
    rows = (tl.program_id(1)*BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(2)*BN + tl.arange(0, BN)).to(tl.int64)
    kk = tl.arange(0, BK).to(tl.int64)
    acc = tl.full((BM, BN), 0, tl.int32)
    for start in range(tl.cdiv(K, BK)):
        inner = start*BK + kk
        a = tl.load(X+c*B*K+rows[:, None]*K+inner[None, :],
                    (rows[:, None] < B) & (inner[None, :] < K), other=0)
        b = tl.load(W+c*O*K+cols[None, :]*K+inner[:, None],
                    (cols[None, :] < O) & (inner[:, None] < K), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
    # Widen before correcting a negative C-style remainder.
    y = ((acc.to(tl.int64) % Q) + Q) % Q
    tl.store(Y+c*B*O+rows[:, None]*O+cols[None, :], y,
             (rows[:, None] < B) & (cols[None, :] < O))


def dot(x, w, q):
    from .backend import bounds, pack_int8
    bounds(q, x.shape[-1], "triton")
    # Actual signed-byte input/weight storage, not INT64 loads followed by
    # a cast in tl.dot. Packing overhead is included in wall/kernel timings.
    x, w = pack_int8(x, q), pack_int8(w, q)
    c, batch, k = x.shape
    o = w.shape[1]
    y = torch.empty((c, batch, o), device=x.device, dtype=torch.int64)
    _dot[(c, triton.cdiv(batch, 32), triton.cdiv(o, 32))](x, w, y, batch, o, k, q)
    return y
