import torch
import json
from pathlib import Path


def pack_document(tokens, sequence_length, pad_id, eos_id):
    """Independent document chunks: never concatenate across split boundaries."""
    tokens = list(tokens)+[eos_id]
    for start in range(0, len(tokens), sequence_length):
        chunk = tokens[start:start+sequence_length]
        if len(chunk) < 2:
            continue
        valid = len(chunk)
        yield {"input_ids": chunk+[pad_id]*(sequence_length-valid),
               "attention_mask": [1]*valid+[0]*(sequence_length-valid),
               "labels": chunk+[-100]*(sequence_length-valid)}


def load_split(directory, name):
    # Cache contains tensors only; no arbitrary pickle execution.
    data = torch.load(str(directory)+f"/{name}.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((Path(directory)/"manifest.json").read_text())
    info = manifest["splits"][name]
    shape = (info["sequences"], manifest["sequence_length"])
    if not isinstance(data, dict) or set(data) != {"input_ids", "attention_mask", "labels"} or any(not isinstance(v, torch.Tensor) or v.dtype != torch.long or tuple(v.shape) != shape for v in data.values()):
        raise ValueError("cache tensor schema/shape mismatch")
    mask, labels = data["attention_mask"], data["labels"]
    if not bool(((mask == 0) | (mask == 1)).all()) or bool((mask[:, 1:] > mask[:, :-1]).any()):
        raise ValueError("cache must use binary right padding")
    if bool((data["input_ids"] < 0).any()) or bool((labels[mask == 0] != -100).any()) or bool((labels[mask == 1] != data["input_ids"][mask == 1]).any()):
        raise ValueError("cache labels/padding mismatch")
    if int(labels[:, 1:].ne(-100).sum()) != info["loss_tokens"] or data["input_ids"].numel() != info["padded_input_tokens"]:
        raise ValueError("cache token-count mismatch")
    return data


def take_batch(data, indices, device, max_tokens=None):
    batch = {key: value[indices].clone().to(device) for key, value in data.items()}
    if max_tokens is not None:
        target = batch["labels"][:, 1:]
        valid = target.ne(-100).reshape(-1)
        positions = valid.nonzero().flatten()
        flat = target.clone().reshape(-1)
        flat[positions[max_tokens:]] = -100
        batch["labels"][:, 1:] = flat.reshape_as(target)
    return batch


def loss_tokens(batch):
    return int(batch["labels"][:, 1:].ne(-100).sum())


def stream_indices(cursor, size, count, seed, permutations):
    """Independent seeded epoch permutations; same seed -> same stream for all methods.

    A local generator makes calibration/evaluation RNG irrelevant to data order.
    The global cursor alone suffices for exact resume, including epoch crossing.
    """
    indices = []
    for position in range(cursor, cursor+size):
        epoch, offset = divmod(position, count)
        if epoch not in permutations:
            permutations.clear()
            permutations[epoch] = torch.randperm(count, generator=torch.Generator().manual_seed(seed+1000003*epoch)).tolist()
        indices.append(permutations[epoch][offset])
    return indices
