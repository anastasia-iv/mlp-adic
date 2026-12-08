"""Honest local per-token affine INT2/4/8, not branded KIVI/KVQuant."""

from dataclasses import dataclass
import torch
from .math import Ring, positive_int
from .packing import pack, unpack, tensor_storage_bytes
from .codecs import BaseCodec


@dataclass
class UniformPacket:
    codes: object
    low: torch.Tensor
    step: torch.Tensor

    @property
    def k(self):
        return self.codes.k

    def prefix(self, k):
        if k != self.k:
            raise ValueError(
                "uniform quantizer is NOT progressive; requantization is a different baseline"
            )
        return self

    def reorder(self, index):
        return UniformPacket(
            self.codes.reorder(index),
            self.low.index_select(0, index.to(self.low.device)),
            self.step.index_select(0, index.to(self.step.device)),
        )

    def bytes_used(self):
        result = self.codes.bytes_used()
        side = tensor_storage_bytes([self.low, self.step])
        result["resident_tensor_bytes"] += side
        result["serialized_bytes"] += (
            self.low.numel() * self.low.element_size()
            + self.step.numel() * self.step.element_size()
        )
        result["side_tensor_bytes"] = side
        return result


class UniformPerToken(BaseCodec):
    def __init__(self, bits, d):
        super().__init__()
        if bits not in (2, 4, 8) or not positive_int(d):
            raise ValueError("uniform bits=2/4/8, d>=1 required")
        self.ring, self.m, self.d = Ring(2, bits), d, d

    @torch.no_grad()
    def encode_pack(self, x, k):
        if k != self.ring.L or x.shape[-1] != self.d or not torch.isfinite(x).all():
            raise ValueError(
                "uniform precision fixed at configured bits; finite [...,d] input required"
            )
        # Float32 side metadata is physically retained and counted per token.
        x = x.float()
        low = x.amin(-1, keepdim=True)
        step = ((x.amax(-1, keepdim=True) - low) / (self.ring.q - 1)).clamp_min(1e-12)
        indices = ((x - low) / step).round().clamp(0, self.ring.q - 1).long()
        return UniformPacket(pack(indices, self.ring, k), low, step)

    def decode_packet(self, payload):
        return payload.low + payload.step * unpack(payload.codes).float()

    def encode(self, x, **kwargs):
        raise ValueError("uniform code requires side metadata; use encode_pack")
