from pathlib import Path
import time
import torch

from .artifacts import digest, new_run, read_json, write_json, verify, seal
from .data import load_documents, SPLITS
from .model import load_model, tokenize_document, synchronize


@torch.no_grad()
def capture(config, output, certificate, device, allow_download=False):
    output = new_run(output, config, device, certificate)
    model, tokenizer = load_model(config, device, allow_download)
    layers = config["layers"]
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(not 0 <= i < model.config.num_hidden_layers for i in layers)
    ):
        raise ValueError("invalid selected decoder layers")
    if config["max_tokens"] > model.config.max_position_embeddings:
        raise ValueError("context exceeds actual checkpoint config")
    documents = load_documents(config["corpus"])
    q_heads = model.config.num_attention_heads
    kv_heads = model.config.num_key_value_heads
    snapshots, handles = {}, []
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    def hook(index):
        def pre(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            B, T, _ = h.shape
            Q = module.q_proj(h).view(B, T, q_heads, module.head_dim).transpose(1, 2)
            K = module.k_proj(h).view(B, T, kv_heads, module.head_dim).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
            snapshots[index] = (Q.detach().cpu().clone(), K.detach().cpu().clone())

        return pre

    for layer in layers:
        handles.append(
            model.model.layers[layer].self_attn.register_forward_pre_hook(
                hook(layer), with_kwargs=True
            )
        )
    rows = []
    statistics = []
    (output / "kv").mkdir()
    synchronize(device)
    start = time.perf_counter()
    try:
        for split in SPLITS:
            subset = sorted(
                (r for r in documents if r["split"] == split),
                key=lambda r: digest([config.get("seed", 0), r["id"]]),
            )
            limit = config.get("documents_per_split")
            if limit is not None:
                subset = subset[:limit]
            for record in subset:
                ids = tokenize_document(tokenizer, record, config["max_tokens"], device)
                snapshots.clear()
                result = model(ids, use_cache=True, return_dict=True)
                captured = {}
                for layer in layers:
                    K, V = (
                        result.past_key_values.layers[layer].keys,
                        result.past_key_values.layers[layer].values,
                    )
                    Q, computed_K = snapshots[layer]
                    torch.testing.assert_close(computed_K, K.cpu(), rtol=0, atol=0)
                    captured[str(layer)] = {
                        "K": K.detach().cpu().clone(),
                        "V": V.detach().cpu().clone(),
                        "Q": Q,
                    }
                    for kind, tensor in [("K", K), ("V", V)]:
                        for head in range(kv_heads):
                            x = tensor[0, head].float()
                            norms = torch.linalg.vector_norm(x, dim=-1)
                            quantiles = torch.tensor([0.5, 0.9, 0.99], device=x.device)
                            statistics.append(
                                {
                                    "id": record["id"],
                                    "split": split,
                                    "layer": layer,
                                    "kind": kind,
                                    "head": head,
                                    "elements": x.numel(),
                                    "mean": float(x.mean()),
                                    "std": float(x.std(unbiased=False)),
                                    "absolute_max": float(x.abs().max()),
                                    "absolute_q50_q90_q99": torch.quantile(
                                        x.abs().flatten(), quantiles
                                    )
                                    .cpu()
                                    .tolist(),
                                    "norm_max": float(norms.max()),
                                    "norm_q50_q90_q99": torch.quantile(norms, quantiles)
                                    .cpu()
                                    .tolist(),
                                }
                            )
                name = f"kv/{digest(record['id'])[:24]}.pt"
                torch.save({"input_ids": ids.cpu(), "layers": captured}, output / name)
                rows.append(
                    {k: record[k] for k in ("id", "document", "split", "text_hash")}
                    | {"file": name, "tokens": ids.shape[-1]}
                )
                del result, captured
    finally:
        for handle in handles:
            handle.remove()
    synchronize(device)
    write_json(
        output / "distributions.json",
        {
            "records": statistics,
            "note": "Descriptive per-document KV distributions; test is not used by fitting/allocation.",
        },
    )
    write_json(
        output / "manifest.json",
        {
            "status": "completed",
            "mode": "OFFLINE_NATIVE_KV_CAPTURE",
            "model": config["model"],
            "revision": config["revision"],
            "dtype": config.get("dtype", "fp32"),
            "corpus_checksums": verify(config["corpus"]),
            "records": rows,
            "layers": layers,
            "num_layers": model.config.num_hidden_layers,
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": model.model.layers[0].self_attn.head_dim,
            "rope": "POST-RoPE K; no second rotation",
            "source_config": config,
            "elapsed_seconds": time.perf_counter() - start,
        },
    )
    seal(output)
    return output


def load_capture(path, split):
    path = Path(path)
    checksums = verify(path)
    manifest = read_json(path / "manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("capture incomplete")
    rows = [r for r in manifest["records"] if r["split"] == split]
    if not rows:
        raise ValueError("empty capture split")
    for row in rows:
        if row["file"] not in checksums:
            raise ValueError("unsealed KV sample")
    return manifest, [
        (r, torch.load(path / r["file"], map_location="cpu", weights_only=True))
        for r in rows
    ]
