import time
from ..diagnostics.sample_gradients import sample_moments, visit_gradients
from ..diagnostics.tree_builder import make_tree
from ..math.preconditioner import fit_operator
from ..math.tree_projectors import TreeProjectors
from ..math.band_statistics import BandStatistics
from ..math.preconditioner import normalized_gains
from ..utils.logging import jsonable


def calibrate(model, groups, blocks, optimizer, data, cfg, device):
    start = time.perf_counter()
    optimizer._row_tree_cache.clear()
    n = cfg.calibration_examples//2
    if len(data["input_ids"]) < cfg.calibration_examples:
        raise ValueError("not enough disjoint calibration sequences for A/B halves")
    fast = cfg.tree != "balanced_gradient_tree" and cfg.operator in {"hierarchical", "identity", "head_block"}
    statistics, trees = {}, {}
    if fast:
        for group in groups:
            name, parameter = group["name"], group["params"][0]
            for head in blocks.get(name, []):
                key, m = (name, head["head"]), head["stop"]-head["start"]
                trees[key] = TreeProjectors(make_tree(cfg.tree, m, cfg.p, cfg.tree_seed), cfg.p)
                statistics[key] = BandStatistics(trees[key], parameter.shape[1])
        def accumulate(name, grad):
            for head in blocks[name]:
                statistics[(name, head["head"])].update(grad[head["start"]:head["stop"]])
        visit_gradients(model, groups, blocks, data, list(range(n)), device, cfg.precision, accumulate)
        cross = {}
    else:
        moments, cross = sample_moments(model, groups, blocks, data, list(range(n)), device, cfg.precision)
    report = []
    for group in groups:
        name, parameter = group["name"], group["params"][0]
        if name not in blocks:
            continue  # LoRA A: ordinary update, explicitly no head-row geometry.
        operators = []
        for head in blocks[name]:
            if fast:
                key = (name, head["head"])
                tree = trees[key]
                values = statistics[key].coefficients()
                gains, flags = normalized_gains(values, tree.ranks, cfg.rho, cfg.alpha, cfg.beta if cfg.operator == "hierarchical" else 0.)
                operator = {"kind": "hierarchical", "lambda": values, "gains": gains, **flags}
            else:
                C = moments[(name, head["head"])]
                tree = TreeProjectors(make_tree(cfg.tree, len(C), cfg.p, cfg.tree_seed, C), cfg.p)
                operator = fit_operator(C, tree, cfg.operator, cfg.rho, cfg.alpha, cfg.beta)
            operators.append({"start": head["start"], "stop": head["stop"], "p": cfg.p,
                              "addresses": tree.addresses, "operator": operator})
            report.append({"parameter": name, "head": head["head"], "operator": jsonable(operator)})
        optimizer.state[parameter]["row_operators"] = operators
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)
    return {"seconds": time.perf_counter()-start, "examples": n, "streaming_band_only": fast,
            "padded_input_tokens": n*cfg.sequence_length, "bands": report,
            "interhead_second_moments": jsonable(cross)}
