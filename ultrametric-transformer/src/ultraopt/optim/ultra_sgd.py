import torch
import copy
from ..math.tree_projectors import TreeProjectors
from ..math.preconditioner import apply_operator


def transform(update, state, match_rms=False, cache=None):
    operators = state.get("row_operators", [])
    if not operators:
        return update
    result = update.clone()
    for spec in operators:
        start, stop = int(spec["start"]), int(spec["stop"])
        key = id(spec)
        if cache is not None and key in cache:
            _, tree, operator = cache[key]
        else:
            tree = TreeProjectors(spec["addresses"].to(dtype=torch.long), int(spec["p"]))
            tree.addresses = tree.addresses.to(update.device)
            operator = {k: v.to(update) if isinstance(v, torch.Tensor) else v for k, v in spec["operator"].items()}
            if operator["kind"] == "hierarchical" and not bool((operator["gains"] > 0).all()):
                raise ValueError("band gains underflowed in parameter dtype; increase rho or reduce beta")
            if cache is not None:
                cache[key] = (spec, tree, operator)  # retain spec so Python cannot reuse its id
        result[start:stop] = apply_operator(update[start:stop], tree, operator)
    if match_rms and bool(update.norm() > 0) and bool(result.norm() > 0):
        result.mul_(update.norm()/result.norm())
    return result


def check_gradients(groups):
    for group in groups:
        for p in group["params"]:
            if p.grad is not None and (p.grad.is_sparse or not bool(torch.isfinite(p.grad).all())):
                raise ValueError("nonfinite/sparse gradient; no optimizer mutation permitted")


class RowOperatorState:
    def load_state_dict(self, state_dict):
        # PyTorch's recursive Optimizer._cast treats strings as Iterables in
        # 2.10. Keep row metadata out of that cast; preserve integer addresses
        # and CPU FP64 coefficients as well as operator kind strings.
        clean = copy.deepcopy(state_dict)
        operators = {index: state.pop("row_operators") for index, state in clean["state"].items() if "row_operators" in state}
        super().load_state_dict(clean)
        self._row_tree_cache = {}
        for saved_group, group in zip(clean["param_groups"], self.param_groups):
            for index, parameter in zip(saved_group["params"], group["params"]):
                if index in operators:
                    self.state[parameter]["row_operators"] = operators[index]


class UltrametricSGD(RowOperatorState, torch.optim.Optimizer):
    def __init__(self, params, lr=.01, momentum=0., weight_decay=0., match_rms=False):
        if lr < 0 or not 0 <= momentum < 1 or weight_decay < 0:
            raise ValueError("invalid SGD options")
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, match_rms=match_rms))
        self._row_tree_cache = {}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        check_gradients(self.param_groups)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state, direction = self.state[p], p.grad
                if group["momentum"]:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = direction.clone()
                    else:
                        state["momentum_buffer"].mul_(group["momentum"]).add_(direction)
                    direction = state["momentum_buffer"]
                direction = transform(direction, state, group["match_rms"], self._row_tree_cache)
                p.mul_(1-group["lr"]*group["weight_decay"])
                p.add_(direction, alpha=-group["lr"])
        return loss
