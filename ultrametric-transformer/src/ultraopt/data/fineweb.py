from pathlib import Path
import torch
from .manifests import content_hash, split_for_hash, verify_cache, tokenizer_fingerprint
from .packing import pack_document
from ..utils.logging import write_json, sha


def prepare(cfg, quotas, max_documents=100000):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    directory = Path(cfg.data_dir)
    if directory.exists():
        raise FileExistsError("immutable cache directory already exists; verify/reuse or choose another path")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision, trust_remote_code=False)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    stream = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True, revision=cfg.data_revision)
    return prepare_from_documents(cfg, tokenizer, stream, quotas, max_documents)


def prepare_from_documents(cfg, tokenizer, documents, quotas, max_documents):
    directory = Path(cfg.data_dir)
    if directory.exists() or set(quotas) != {"train", "calibration", "validation", "test"} or min(quotas.values()) < 1:
        raise ValueError("new directory and four positive quotas required")
    directory.mkdir(parents=True)
    rows = {name: [] for name in quotas}
    hashes, ids, seen_hashes, seen_ids = {k: [] for k in quotas}, {k: [] for k in quotas}, set(), set()
    for scanned, document in enumerate(documents, 1):
        if scanned > max_documents:
            break
        text = document["text"]
        value, doc_id = content_hash(text), str(document["id"])
        if value in seen_hashes or doc_id in seen_ids:
            continue
        seen_hashes.add(value)
        seen_ids.add(doc_id)
        name = split_for_hash(value, cfg.seed)
        if len(rows[name]) >= quotas[name]:
            continue
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        for chunk in pack_document(encoded, cfg.sequence_length, tokenizer.pad_token_id, tokenizer.eos_token_id):
            rows[name].append(chunk)
            hashes[name].append(value)
            ids[name].append(doc_id)
            if len(rows[name]) >= quotas[name] or name == "calibration":
                break
        if all(len(rows[k]) == quotas[k] for k in quotas):
            break
    if any(len(rows[k]) != quotas[k] for k in quotas):
        write_json(directory/"failure.json", {"reason": "document scan quota exhausted", "counts": {k: len(v) for k, v in rows.items()}})
        raise ValueError("incomplete cache; no usable manifest written")
    tokenizer.save_pretrained(directory/"tokenizer")
    manifest = {"schema_version": 1, "source": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "revision": cfg.data_revision,
                "model_id": cfg.model_id, "tokenizer_revision": cfg.model_revision, "seed": cfg.seed,
                "sequence_length": cfg.sequence_length, "packing": "per-document chunks with EOS, right padding; boundary next-token losses omitted",
                "calibration_policy": "one sequence per distinct reserved document; disjoint A/B halves; excluded from optimizer token stream",
                "splits": {}, "files": {}}
    for name, values in rows.items():
        tensors = {key: torch.tensor([v[key] for v in values], dtype=torch.long) for key in values[0]}
        torch.save(tensors, directory/f"{name}.pt")
        manifest["splits"][name] = {"document_ids": ids[name], "document_hashes": hashes[name],
                                     "sequences": len(values), "loss_tokens": int(tensors["labels"][:, 1:].ne(-100).sum()),
                                     "padded_input_tokens": tensors["input_ids"].numel()}
    manifest["files"] = {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    manifest["tokenizer_sha256"] = tokenizer_fingerprint(manifest["files"])
    write_json(directory/"manifest.json", manifest)
    return verify_cache(directory)
