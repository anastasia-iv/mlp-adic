"""Optional exact-forward, real-backward STE, explicitly a heuristic.

Never imported by the exact backend. The returned tensor is a float64 carrier
for an exactly computed integer output; its gradient is the Jacobian of a
separate real modular polynomial with straight-through rounding. This is not
a p-adic derivative or a gradient of the discrete native loss.
"""

import torch
from torch import nn

from padic_nn.models.torch_native import TorchNativeModel


class RelaxationSTE(nn.Module):
    native_arithmetic_forward = True
    native_mathematical_optimizer = False
    surrogate_description = "real modular polynomial Jacobian; straight-through parameter rounding"

    def __init__(self, space, ring, initial_parameters):
        super().__init__()
        if ring.modulus > 2**53:
            raise ValueError("float64 output carrier cannot exactly represent every residue")
        if len(initial_parameters) != space.parameter_count:
            raise ValueError("wrong parameter count")
        for value in initial_parameters:
            ring.require_element(value)
        self.space, self.ring = space, ring
        self.master = nn.Parameter(torch.tensor(initial_parameters, dtype=torch.float64))

    def forward(self, x):
        if x.dtype != torch.int64:
            raise TypeError("native forward inputs must be torch.int64")
        if not torch.isfinite(self.master).all():
            raise ValueError("non-finite real master parameter in surrogate")
        rounded = self.master.detach().round().remainder(self.ring.modulus).to(torch.int64)
        model = self.space.build(rounded.cpu().tolist(), self.ring)
        if self.space.family in {"affine", "scalar", "gated"}:
            exact = TorchNativeModel(model, self.ring).to(x.device)(x)
        else:
            exact = torch.tensor([model(row, self.ring) for row in x.cpu().tolist()], dtype=torch.int64, device=x.device)
        theta = self.master + (rounded.to(torch.float64)-self.master).detach()
        cursor = 0
        modulus = self.ring.modulus

        def take(n):
            nonlocal cursor
            result = theta[cursor:cursor+n]
            cursor += n
            return result

        def linear(rows, columns):
            weight, bias = take(rows*columns).reshape(rows, columns), take(rows)
            return lambda value: (value @ weight.T + bias).remainder(modulus)

        h = x.to(torch.float64)
        family, width, depth = self.space.family, self.space.width, self.space.depth
        if family == "affine":
            relaxed = linear(1, self.space.input_width)(h)
        elif family == "polynomial":
            n = self.space.input_width
            c = take(self.space.parameter_count)
            relaxed = c[0] + (h*c[1:1+n]).sum(-1, keepdim=True)
            index = 1 + n
            for i in range(n):
                for j in range(i, n):
                    relaxed = relaxed + c[index]*h[:, i:i+1]*h[:, j:j+1]
                    index += 1
            relaxed = relaxed.remainder(modulus)
        elif family == "bilinear":
            u, v, c = (linear(1, self.space.input_width) for _ in range(3))
            relaxed = (u(h)*v(h)+c(h)).remainder(modulus)
        else:
            h = linear(width, self.space.input_width)(h)
            if family == "scalar":
                h = (h*h).remainder(modulus)
                for _ in range(depth-1):
                    h = linear(width, width)(h)
                    h = (h*h).remainder(modulus)
            else:
                for _ in range(depth):
                    u, v, c = (linear(width, width) for _ in range(3))
                    weight = take(width*width).reshape(width, width)
                    z = (u(h)*v(h)+c(h)).remainder(modulus)
                    h = (h+z @ weight.T).remainder(modulus)
            relaxed = linear(1, width)(h)
        return exact.to(torch.float64) + (relaxed - relaxed.detach())
