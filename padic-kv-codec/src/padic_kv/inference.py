"""Real cache use at every forward; eager reference, not a fused fast path."""

import math
import time
import torch
from .artifacts import write_json, seal, verify
from .bank import load_bank, check_model_bank
from .cache import PackedCache
from .data import load_documents
from .evaluation import evaluation_run
from .model import load_model, tokenize_document, synchronize


def memory_start(device):
    synchronize(device)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


def memory_end(device):
    synchronize(device)
    if str(device).startswith("cuda"):
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return {
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "note": "CPU run; no VRAM measurement",
    }


def fresh_cache(model, bank, layers, ids):
    return PackedCache(model.config, bank, layers, tuple(ids))


@torch.no_grad()
def sequence_nll(model, ids, cache):
    # Teacher forcing: each position uses reconstructed cached past. No native
    # cache is secretly substituted. Token loss at t predicts original t+1.
    total = 0.0
    for t in range(ids.shape[-1] - 1):
        out = model(
            ids[:, t : t + 1], past_key_values=cache, use_cache=True, return_dict=True
        )
        total += float(
            torch.nn.functional.cross_entropy(
                out.logits[:, -1].float(), ids[:, t + 1], reduction="sum"
            )
        )
    count = ids.shape[0] * (ids.shape[-1] - 1)
    return total, count


def _setup(config, output, certificate, device, allow_download):
    output, split = evaluation_run(config, output, certificate, device)
    model, tokenizer = load_model(config, device, allow_download)
    if (
        config["max_tokens"] + config.get("new_tokens", 0)
        > model.config.max_position_embeddings
    ):
        raise ValueError("context exceeds checkpoint maximum")
    if config.get("bank"):
        bm, bank = load_bank(
            config["bank"], device, config.get("k"), config.get("policy")
        )
        check_model_bank(config, bm)
        # Compare corpus fingerprints, independent of local filesystem location.
        if bm["corpus_checksums"] != verify(config["corpus"]):
            raise ValueError("inference corpus differs from frozen split manifest")
        layers = bm["layers"]
    else:
        bank, layers = None, []
    records = load_documents(config["corpus"], split)
    limit = config.get("max_documents")
    if limit is not None:
        records = records[:limit]
    return output, model, tokenizer, bank, layers, records, split


@torch.no_grad()
def run_nll(config, output, certificate, device="cpu", allow_download=False):
    output, model, tokenizer, bank, layers, records, split = _setup(
        config, output, certificate, device, allow_download
    )
    rows = []
    # Warmup is separate and discarded. A fresh cache per document always.
    first = tokenize_document(
        tokenizer, records[0], min(8, config["max_tokens"]), device
    )
    sequence_nll(model, first, fresh_cache(model, bank, layers, ["warmup"]))
    for record in records:
        ids = tokenize_document(tokenizer, record, config["max_tokens"], device)
        reference = fresh_cache(model, None, [], [record["id"]])
        reference_loss, count = sequence_nll(model, ids, reference)
        del reference
        cache = fresh_cache(model, bank, layers, [record["id"]])
        memory_start(device)
        start = time.perf_counter()
        loss, count = sequence_nll(model, ids, cache)
        memory = memory_end(device)
        rows.append(
            {
                "id": record["id"],
                "document": record["document"],
                "tokens_predicted": count,
                "loss_sum": loss,
                "reference_loss_sum": reference_loss,
                "nll": loss / count,
                "reference_nll": reference_loss / count,
                "seconds": time.perf_counter() - start,
                "cache_bytes": cache.bytes_report(),
                "memory": memory,
            }
        )
        del cache
    count = sum(r["tokens_predicted"] for r in rows)
    nll = sum(r["loss_sum"] for r in rows) / count
    ref = sum(r["reference_loss_sum"] for r in rows) / count
    write_json(
        output / "metrics.json",
        {
            "status": "completed",
            "experiment": "C-E3",
            "split": split,
            "token_weighted_nll": nll,
            "perplexity": math.exp(nll) if nll < 700 else None,
            "reference_nll": ref,
            "nll_gap": nll - ref,
            "tokens_predicted": count,
            "records": rows,
            "attention_backend": "eager",
            "protocol": "incremental teacher forcing; fresh cache per document",
        },
    )
    seal(output)
    return output


@torch.no_grad()
def generate_batch(model, ids, mask, cache, new_tokens, device):
    # Left padding and explicit position ids; cache_position remains physical.
    positions = mask.long().cumsum(-1) - 1
    positions.masked_fill_(mask == 0, 0)
    memory_start(device)
    start = time.perf_counter()
    out = model(
        ids,
        attention_mask=mask,
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
    )
    synchronize(device)
    prefill = time.perf_counter() - start
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    generated = [token]
    times = []
    for _ in range(new_tokens - 1):
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
        pos = mask.sum(-1, keepdim=True) - 1
        synchronize(device)
        step = time.perf_counter()
        out = model(
            token,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        synchronize(device)
        times.append(time.perf_counter() - step)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
    memory = memory_end(device)
    return torch.cat(generated, 1), {
        "ttft_seconds": prefill,
        "prefill_tokens": int(mask[:, : ids.shape[-1]].sum()),
        "tpot_seconds": sum(times) / len(times) if times else None,
        "decode_tokens_per_second": ids.shape[0] * len(times) / sum(times)
        if times
        else None,
        "end_to_end_seconds": time.perf_counter() - start,
        "new_tokens_per_sequence": new_tokens,
        "batch_size": ids.shape[0],
        "memory": memory,
        "cache_bytes": cache.bytes_report(),
    }


@torch.no_grad()
def run_generation(config, output, certificate, device="cpu", allow_download=False):
    if config.get("new_tokens", 0) < 1 or config.get("batch_size", 1) not in (1, 4, 8):
        raise ValueError("positive new_tokens and batch_size 1/4/8 required")
    output, model, tokenizer, bank, layers, records, split = _setup(
        config, output, certificate, device, allow_download
    )
    rows = []
    batch_size = config.get("batch_size", 1)
    first = tokenize_document(
        tokenizer, records[0], min(8, config["max_tokens"]), device
    )
    generate_batch(
        model,
        first,
        torch.ones_like(first),
        fresh_cache(model, bank, layers, ["warmup"]),
        2,
        device,
    )
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        sequences = [
            tokenize_document(tokenizer, r, config["max_tokens"], device)[0]
            for r in batch
        ]
        length = max(len(s) for s in sequences)
        pad = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        ids = torch.full((len(batch), length), pad, device=device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(sequences):
            ids[i, -len(s) :] = s
            mask[i, -len(s) :] = 1
        cache = fresh_cache(model, bank, layers, [r["id"] for r in batch])
        tokens, metrics = generate_batch(
            model, ids, mask, cache, config["new_tokens"], device
        )
        rows.append(
            {
                "ids": [r["id"] for r in batch],
                "documents": [r["document"] for r in batch],
                "tokens": tokens.cpu().tolist(),
                "generated_text": tokenizer.batch_decode(
                    tokens, skip_special_tokens=True
                ),
                **metrics,
            }
        )
        del cache
    write_json(
        output / "metrics.json",
        {
            "status": "completed",
            "experiment": "C-E4",
            "split": split,
            "records": rows,
            "protocol": "greedy fixed-length generation; EOS does not stop; final sampled token is not appended to KV",
            "long_context_quality": "not scored by this command; use independently versioned benchmark tasks",
        },
    )
    seal(output)
    return output
