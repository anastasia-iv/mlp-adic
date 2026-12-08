"""C3 offline allocation reference; exact accounting, greedy is NOT an optimum."""

import heapq
import torch


def allocate(
    errors,
    plane_cost,
    budget,
    *,
    method="greedy",
    seed=0,
    split="calibration",
    metadata_per_group=9,
):
    """errors[g,k] estimated ONLY on train/calibration. Mandatory uint8 k and
    int64 start-offset cost 9 bytes/group. Uniform/random get the SAME budget.
    No independent test labels, no claim of PM-KVQ/GSRQ reproduction.
    """
    if split not in ("train", "calibration"):
        raise ValueError("allocation fitting must not inspect validation/test targets")
    if (
        errors.ndim != 2
        or errors.shape[1] < 2
        or not torch.isfinite(errors).all()
        or torch.any(errors < 0)
    ):
        raise ValueError("finite nonnegative [groups,L+1] errors required")
    n, L = errors.shape[0], errors.shape[1] - 1
    if (
        any(
            not isinstance(v, int) or isinstance(v, bool)
            for v in (plane_cost, budget, metadata_per_group)
        )
        or metadata_per_group < 0
    ):
        raise ValueError("byte costs/budget must be nonnegative integers")
    if n < 1 or plane_cost < 1 or budget < n * metadata_per_group or L > 255:
        raise ValueError("invalid budget/dimensions; metadata must fit")
    slots = min(n * L, (budget - n * metadata_per_group) // plane_cost)
    k = torch.zeros(n, dtype=torch.long)
    if method == "greedy":
        queue = [(-(float(errors[g, 0]) - float(errors[g, 1])), g) for g in range(n)]
        heapq.heapify(queue)
        for _ in range(slots):
            _, g = heapq.heappop(queue)
            k[g] += 1
            level = int(k[g])
            if level < L:
                heapq.heappush(
                    queue, (-(float(errors[g, level]) - float(errors[g, level + 1])), g)
                )
    elif method in ("uniform", "random"):
        generator = torch.Generator().manual_seed(seed)
        if method == "uniform":
            k.fill_(slots // n)
            k[: slots % n] += 1
        else:
            for _ in range(slots):
                eligible = torch.where(k < L)[0]
                g = eligible[
                    torch.randint(len(eligible), (1,), generator=generator)
                ].item()
                k[g] += 1
    else:
        raise ValueError("allocation method must be greedy/uniform/random")
    return {
        "levels": k.tolist(),
        "allocated_bytes": int(k.sum()) * plane_cost + n * metadata_per_group,
        "budget": budget,
        "method": method,
        "seed": seed,
        "fitted_split": split,
        "estimated_mean_error": float(errors[torch.arange(n), k].mean()),
    }


@torch.no_grad()
def fit_allocation(config, output, certificate, device="cpu"):
    """Static per-K/V-head policy, trained on calibration; no runtime oracle.

    Costs refer to a declared reference context/batch. Codebook cost and uint8
    head levels are included. No per-token indices are needed for this policy.
    """
    from .artifacts import new_run, write_json, seal, verify, sha
    from .capture import load_capture
    from .bank import load_bank, head_samples, atomic_save
    from .packing import plane_bytes, tensor_storage_bytes

    output = new_run(output, config, device, certificate)
    manifest, samples = load_capture(config["capture"], "calibration")
    bm, bank = load_bank(config["bank"], device)
    if bm["capture_checksums"] != verify(config["capture"]):
        raise ValueError("policy capture/bank mismatch")
    keys = sorted(bank.codecs)
    costs, depths, errors = [], [], []
    tokens, batch = config["reference_tokens"], config.get("reference_batch", 1)
    if (
        not isinstance(tokens, int)
        or tokens < 1
        or not isinstance(batch, int)
        or batch < 1
    ):
        raise ValueError("positive reference context/batch required")
    for key in keys:
        codec = bank.codecs[key]
        if codec.__class__.__name__ == "UniformPerToken" or not getattr(
            codec, "progressive", True
        ):
            raise ValueError(
                "C3 requires progressive codecs, not independently quantized uniform bits"
            )
        layer, kind, head = key.split(":")
        x = head_samples(
            samples,
            int(layer),
            kind,
            int(head),
            config.get("max_vectors", 4096),
            config.get("seed", 0),
        ).to(device)
        z = codec.encode(x)
        errors.append(
            [
                float((x - codec.decode(z, k)).square().mean())
                for k in range(codec.ring.L + 1)
            ]
        )
        costs.append(tokens * batch * plane_bytes(codec.ring.p, codec.m))
        depths.append(codec.ring.L)
    if len(set(costs)) != 1 or len(set(depths)) != 1:
        raise ValueError(
            "this exact equal-cost allocator requires equal p,m,L per head"
        )
    codec_bytes = tensor_storage_bytes(bank.tensors())
    result = allocate(
        torch.tensor(errors),
        costs[0],
        config["budget_bytes"] - codec_bytes,
        method=config.get("method", "greedy"),
        seed=config.get("seed", 0),
        metadata_per_group=1,
    )
    levels = dict(zip(keys, result["levels"]))
    atomic_save(torch.tensor(result["levels"], dtype=torch.uint8), output / "levels.pt")
    write_json(
        output / "policy.json",
        {
            "status": "frozen_calibration_policy",
            "levels": levels,
            "metadata_file": "levels.pt",
            "metadata_sha256": sha(output / "levels.pt"),
            "bank_checksums": verify(config["bank"]),
            "calibration_capture_checksums": verify(config["capture"]),
            "codec_bytes": codec_bytes,
            "reference_tokens": tokens,
            "reference_batch": batch,
            "estimated_total_tensor_bytes": result["allocated_bytes"] + codec_bytes,
            "total_budget_bytes": config["budget_bytes"],
            "allocation": result,
            "scope": "static per-K/V-head policy; equal packed-plane costs; reconstruction-MSE sensitivity; no claim of global optimality",
            "scope_of_budget": "selected layers only, reference context/batch, codebooks + payload + uint8 levels; excludes identity layers, scratch, Python containers",
        },
    )
    seal(output)
    return output
