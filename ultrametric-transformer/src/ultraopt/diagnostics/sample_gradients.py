import torch
from ..data.packing import take_batch, loss_tokens
from ..train.evaluate import nll_sum, autocast


def visit_gradients(model, groups, blocks, data, indices, device, precision, visitor):
    names = [g["name"] for g in groups if g["name"] in blocks]
    params = [g["params"][0] for g in groups if g["name"] in blocks]
    training = model.training
    model.eval()
    cuda_devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    if not indices:
        raise ValueError("independent calibration examples required")
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for index in indices:
                batch = take_batch(data, [index], device)
                count = loss_tokens(batch)
                if not count:
                    raise ValueError("example has no causal target")
                with autocast(device, precision):
                    loss = nll_sum(model, batch)/count
                grads = torch.autograd.grad(loss, params)
                for name, grad in zip(names, grads):
                    grad = grad.detach().to(device="cpu", dtype=torch.float64)
                    if not torch.isfinite(grad).all():
                        raise FloatingPointError("nonfinite independent calibration gradient")
                    visitor(name, grad)
    finally:
        model.train(training)


def sample_moments(model, groups, blocks, data, indices, device, precision, full_interhead=False):
    """One example's token-mean NLL per backward; never square a batch-mean gradient.

    Accumulates row moments in CPU FP64, without retaining N full gradients.
    Evaluation mode and fork_rng avoid changing training dropout/RNG state.
    """
    names = [g["name"] for g in groups if g["name"] in blocks]
    params = [g["params"][0] for g in groups if g["name"] in blocks]
    sums, cross, joint = {}, {}, {}
    for name, parameter in zip(names, params):
        for head in blocks[name]:
            m = head["stop"]-head["start"]
            sums[(name, head["head"])] = torch.zeros(m, m, dtype=torch.float64)
        cross[name] = torch.zeros(len(blocks[name]), len(blocks[name]), dtype=torch.float64)
        if full_interhead:
            joint[name] = torch.zeros(parameter.shape[0], parameter.shape[0], dtype=torch.float64)
    def accumulate(name, grad):
        flattened = []
        for head in blocks[name]:
            G = grad[head["start"]:head["stop"]]
            sums[(name, head["head"])].add_(G@G.T/G.shape[1])
            flattened.append(G.flatten())
        stacked = torch.stack(flattened)
        cross[name].add_(stacked@stacked.T/stacked.shape[1])
        if full_interhead:
            joint[name].add_(grad@grad.T/grad.shape[1])
    visit_gradients(model, groups, blocks, data, indices, device, precision, accumulate)
    reports = {}
    for name in names:
        report = {"aligned_channel_gram": cross[name]/len(indices), "full_off_head_diagnostic": full_interhead}
        if full_interhead:
            C = joint[name]/len(indices)
            blocks_energy = torch.tensor([[float(C[a["start"]:a["stop"], b["start"]:b["stop"]].square().sum())
                                           for b in blocks[name]] for a in blocks[name]], dtype=torch.float64)
            report.update(cross_head_block_frobenius=blocks_energy.sqrt(),
                          off_head_frobenius_energy_fraction=float((blocks_energy.sum()-blocks_energy.trace()).clamp_min(0)/blocks_energy.sum().clamp_min(1e-300)))
        reports[name] = report
    return {k: v/len(indices) for k, v in sums.items()}, reports
