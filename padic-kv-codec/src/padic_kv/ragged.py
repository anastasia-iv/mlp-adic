"""Exact adaptive per-vector packing reference (not used by static HF policy)."""

from dataclasses import dataclass
import torch
from .math import Ring
from .packing import pack, unpack, PackedCodes, plane_bytes, tensor_storage_bytes


@dataclass
class RaggedCodes:
    payload: torch.Tensor
    levels: torch.Tensor
    starts: torch.Tensor
    p: int
    L: int
    m: int

    def unpack(self):
        width = plane_bytes(self.p, self.m)
        n = len(self.levels)
        if (
            self.levels.dtype != torch.uint8
            or self.starts.dtype != torch.int64
            or self.starts.shape != (n,)
        ):
            raise ValueError("invalid adaptive metadata")
        offset = 0
        rows = []
        for i, k in enumerate(self.levels.tolist()):
            Ring(self.p, self.L).level(k)
            if int(self.starts[i]) != offset:
                raise ValueError("noncanonical adaptive offsets")
            size = k * width
            data = self.payload[offset : offset + size].reshape(k, width)
            rows.append(unpack(PackedCodes(data, self.p, self.L, self.m, k)))
            offset += size
        if offset != self.payload.numel():
            raise ValueError("invalid adaptive payload length")
        return torch.stack(rows)

    def bytes_used(self):
        return tensor_storage_bytes([self.payload, self.levels, self.starts])


def pack_ragged(z, ring, levels):
    if z.ndim != 2 or len(z) == 0 or len(levels) != len(z) or ring.L > 255:
        raise ValueError(
            "nonempty [groups,m] and one uint8-compatible level/group required"
        )
    chunks = []
    starts = []
    offset = 0
    for row, k in zip(z, levels):
        ring.level(k)
        data = pack(row, ring, k).data.flatten()
        starts.append(offset)
        offset += len(data)
        chunks.append(data)
    return RaggedCodes(
        torch.cat(chunks),
        torch.tensor(levels, device=z.device, dtype=torch.uint8),
        torch.tensor(starts, device=z.device, dtype=torch.int64),
        ring.p,
        ring.L,
        z.shape[-1],
    )
