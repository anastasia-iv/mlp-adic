import math
import torch
from .ultra_sgd import transform, check_gradients, RowOperatorState


class UltrametricAdamW(RowOperatorState, torch.optim.Optimizer):
    """FP32 Adam moments FIRST, hierarchical transformation of update SECOND.

    Decoupled decay is not preconditioned. No descent claim for Adam momentum.
    Reference: torch.optim.AdamW(fused=False, foreach=False, amsgrad=False).
    """
    def __init__(self, params, lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=.01, match_rms=False):
        if lr < 0 or eps <= 0 or weight_decay < 0 or any(not 0 <= b < 1 for b in betas):
            raise ValueError("invalid AdamW options")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, match_rms=match_rms))
        self._row_tree_cache = {}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        check_gradients(self.param_groups)
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.float32:
                    raise TypeError("UltrametricAdamW requires FP32 trainable/master parameters")
                state = self.state[p]
                if "exp_avg" not in state:
                    state.update(step=torch.tensor(0.), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                state["step"] += 1
                step = float(state["step"])
                state["exp_avg"].lerp_(p.grad, 1-beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(p.grad, p.grad, value=1-beta2)
                denominator = (state["exp_avg_sq"].sqrt()/math.sqrt(1-beta2**step)).add_(group["eps"])
                direction = (state["exp_avg"]/(1-beta1**step))/denominator
                direction = transform(direction, state, group["match_rms"], self._row_tree_cache)
                p.mul_(1-group["lr"]*group["weight_decay"])
                p.add_(direction, alpha=-group["lr"])
        return loss
