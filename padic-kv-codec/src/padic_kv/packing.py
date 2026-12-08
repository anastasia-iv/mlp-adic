"""Exact oracle-compatible per-group digit-plane bytes, CPU/CUDA Torch reference.

No int64 representation of an entire p**m plane: byte arithmetic avoids overflow
even when m is large. Slow unfused reference, NOT a high-throughput bitpack kernel.
"""

from dataclasses import dataclass
import struct
import torch
from .math import Ring, positive_int


def plane_bytes(p, m):
    Ring(p, 1)
    if not positive_int(m):
        raise ValueError("m>=1 required")
    return ((p**m - 1).bit_length() + 7) // 8


@dataclass
class PackedCodes:
    data: torch.Tensor  # [...groups,k,plane_bytes], actual uint8 storage
    p: int
    L: int
    m: int
    k: int

    def __post_init__(self):
        Ring(self.p, self.L).level(self.k)
        if (
            self.data.dtype != torch.uint8
            or self.data.ndim < 2
            or self.data.shape[-2:] != (self.k, plane_bytes(self.p, self.m))
        ):
            raise ValueError("invalid packed shape/dtype")
        if max(self.p, self.L, self.m, self.k) > 65535 or self.data.ndim - 2 > 255:
            raise ValueError("metadata format limits exceeded")
        self.header = struct.pack(
            "<4sHHHHB", b"PKV1", self.p, self.L, self.m, self.k, self.data.ndim - 2
        )
        self.header += b"".join(struct.pack("<Q", s) for s in self.data.shape[:-2])

    def prefix(self, k):
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= self.k:
            raise ValueError("cannot upgrade erased precision")
        # contiguous() alone can retain the backing full-precision storage!
        return PackedCodes(self.data[..., :k, :].clone(), self.p, self.L, self.m, k)

    def bytes_used(self):
        return {
            "payload_bytes": self.data.numel(),
            "resident_tensor_bytes": self.data.untyped_storage().nbytes(),
            "host_header_bytes": len(self.header),
            "serialized_bytes": self.data.numel() + len(self.header),
        }

    def reorder(self, index):
        if self.data.ndim < 3:
            raise ValueError("no batch dimension")
        return PackedCodes(
            self.data.index_select(0, index.to(self.data.device)),
            self.p,
            self.L,
            self.m,
            self.k,
        )


def pack(z, ring, k):
    ring.level(k)
    ring.check(z)
    m, shape = z.shape[-1], z.shape[:-1]
    width = plane_bytes(ring.p, m)
    planes = []
    for j in range(k):
        digits = (z // ring.p**j) % ring.p
        buffer = torch.zeros((*shape, width), dtype=torch.long, device=z.device)
        for c in reversed(range(m)):
            carry = digits[..., c]
            for byte in range(width):
                value = buffer[..., byte] * ring.p + carry
                buffer[..., byte] = value % 256
                carry = value // 256
        planes.append(buffer.to(torch.uint8))
    data = (
        torch.stack(planes, -2)
        if k
        else torch.empty((*shape, 0, width), dtype=torch.uint8, device=z.device)
    )
    return PackedCodes(data, ring.p, ring.L, m, k)


def unpack(payload):
    ring = Ring(payload.p, payload.L)
    shape, width = payload.data.shape[:-2], payload.data.shape[-1]
    z = torch.zeros((*shape, payload.m), dtype=torch.long, device=payload.data.device)
    for j in range(payload.k):
        plane = payload.data[..., j, :].long().clone()
        for c in range(payload.m):
            carry = torch.zeros(shape, dtype=torch.long, device=plane.device)
            for byte in reversed(range(width)):
                value = carry * 256 + plane[..., byte]
                plane[..., byte] = value // ring.p
                carry = value % ring.p
            z[..., c] += carry * ring.p**j
        if torch.any(plane):
            raise ValueError("noncanonical plane >= p**m")
    return z


def tensor_storage_bytes(tensors):
    """Deduplicate REAL tensor storage, not idealized numel*bits."""
    seen, total = set(), 0
    for t in tensors:
        if t is None:
            continue
        storage = t.untyped_storage()
        identity = (str(t.device), storage.data_ptr(), storage.nbytes())
        if identity not in seen:
            seen.add(identity)
            total += storage.nbytes()
    return total
