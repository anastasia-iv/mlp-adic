"""Batched exact PyTorch implementations of M0/M1/M2 (optional dependency)."""

import torch
from torch import nn

from padic_nn.arithmetic.torch_modular import modular_add, modular_matmul, modular_multiply
from padic_nn.functions.compatible import square, cubic
from .affine import AffineLayer
from .scalar_mlp import ScalarMLP
from .gated_resnet import GatedResNet


class TorchAffine(nn.Module):
    def __init__(self, layer, ring):
        super().__init__()
        self.ring = ring
        self.register_buffer("weight", torch.tensor([[ring.normalize(x) for x in row] for row in layer.weight], dtype=torch.int64))
        self.register_buffer("bias", torch.tensor([ring.normalize(x) for x in layer.bias], dtype=torch.int64))

    def forward(self, x):
        return modular_add(modular_matmul(x, self.weight.T, self.ring), self.bias, self.ring)


class TorchGatedBlock(nn.Module):
    def __init__(self, block, ring):
        super().__init__()
        self.ring = ring
        self.u = TorchAffine(AffineLayer(block.u, block.a), ring)
        self.v = TorchAffine(AffineLayer(block.v, block.b), ring)
        self.c = TorchAffine(AffineLayer(block.c_matrix, block.c_bias), ring)
        self.output = TorchAffine(AffineLayer(block.output, [0] * len(block.output)), ring)
        self.register_buffer("scale", torch.tensor(ring.normalize(block.residual_scale), dtype=torch.int64))

    def forward(self, x):
        z = modular_add(modular_multiply(self.u(x), self.v(x), self.ring), self.c(x), self.ring)
        return modular_add(x, modular_multiply(self.output(z), self.scale, self.ring), self.ring)


class TorchNativeModel(nn.Module):
    """Integer weights are buffers, so ordinary autograd is not a trainer."""

    def __init__(self, model, ring, max_lut_entries=65_536):
        super().__init__()
        self.ring = ring
        self.kind = type(model).__name__
        if isinstance(model, AffineLayer):
            self.layers = nn.ModuleList([TorchAffine(model, ring)])
        elif isinstance(model, ScalarMLP):
            self.layers = nn.ModuleList(TorchAffine(layer, ring) for layer in model.layers)
            self.activation_count = len(model.activations)
            self.activation_kinds = []
            for i, activation in enumerate(model.activations):
                if activation is square:
                    self.activation_kinds.append("square")
                elif activation is cubic:
                    self.activation_kinds.append("cubic")
                else:
                    if ring.modulus > max_lut_entries:
                        raise ValueError("scalar activation LUT exceeds configured limit")
                    self.activation_kinds.append("lut")
                    self.register_buffer(f"lut_{i}", torch.tensor([activation(x, ring) for x in range(ring.modulus)], dtype=torch.int64))
        elif isinstance(model, GatedResNet):
            self.encoder, self.decoder = TorchAffine(model.encoder, ring), TorchAffine(model.decoder, ring)
            self.blocks = nn.ModuleList(TorchGatedBlock(block, ring) for block in model.blocks)
        else:
            raise TypeError("only native affine, scalar and gated models are supported")

    def forward(self, x):
        if self.kind == "GatedResNet":
            h = self.encoder(x)
            for block in self.blocks:
                h = block(h)
            return self.decoder(h)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.kind == "ScalarMLP" and i < self.activation_count:
                kind = self.activation_kinds[i]
                if kind == "square":
                    x = modular_multiply(x, x, self.ring)
                elif kind == "cubic":
                    x = modular_multiply(modular_multiply(x, x, self.ring), x, self.ring)
                else:
                    x = getattr(self, f"lut_{i}")[x]
        return x
