import hashlib
import json
from pathlib import Path
import re
from ..utils.logging import sha


def content_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def split_for_hash(value, seed):
    bucket = int(hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()[:16], 16) % 1000
    return "train" if bucket < 700 else "calibration" if bucket < 800 else "validation" if bucket < 900 else "test"


def tokenizer_fingerprint(files):
    values = {name: value for name, value in files.items() if name.startswith("tokenizer/")}
    if not values:
        raise ValueError("tokenizer files missing from cache manifest")
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_cache_config(manifest, cfg):
    expected = {"source": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "model_id": cfg.model_id,
                "sequence_length": cfg.sequence_length, "tokenizer_revision": cfg.model_revision, "revision": cfg.data_revision}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("cache/config source, model/tokenizer revision or length mismatch")


def independent_indices(manifest, name, maximum):
    """At most one sequence per document for heldout per-example diagnostics."""
    selected, seen = [], set()
    for index, value in enumerate(manifest["splits"][name]["document_ids"]):
        if value not in seen:
            selected.append(index)
            seen.add(value)
            if len(selected) == maximum:
                break
    return selected


def verify_cache(directory):
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    names = {"train", "calibration", "validation", "test"}
    if manifest.get("schema_version") != 1 or set(manifest.get("splits", {})) != names:
        raise ValueError("unsupported/incomplete cache manifest; regenerate using prepare_data.py")
    if not {name+".pt" for name in names} <= set(manifest.get("files", {})):
        raise ValueError("cache manifest must hash all four tensor splits")
    if manifest.get("tokenizer_sha256") != tokenizer_fingerprint(manifest["files"]):
        raise ValueError("tokenizer fingerprint mismatch")
    actual_files = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file() and p != directory/"manifest.json"}
    if actual_files != set(manifest["files"]):
        raise ValueError("immutable cache file list mismatch")
    for name, value in manifest["files"].items():
        if not (directory/name).resolve().is_relative_to(directory.resolve()):
            raise ValueError("cache file path escapes cache directory")
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("invalid cache checksum")
        if sha(directory/name) != value:
            raise ValueError("token cache checksum mismatch")
    for name, info in manifest["splits"].items():
        count = info.get("sequences")
        if type(count) is not int or count < 1 or len(info["document_ids"]) != count or len(info["document_hashes"]) != count:
            raise ValueError("document manifest length mismatch")
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in info["document_hashes"]):
            raise ValueError("invalid document content hash")
    sets = {name: set(info["document_hashes"]) for name, info in manifest["splits"].items()}
    id_sets = {name: set(info["document_ids"]) for name, info in manifest["splits"].items()}
    if len(id_sets["calibration"]) != len(manifest["splits"]["calibration"]["document_ids"]):
        raise ValueError("calibration must contain one example per distinct document for disjoint A/B halves")
    for i, a in enumerate(sets):
        for b in list(sets)[i+1:]:
            if sets[a] & sets[b] or id_sets[a] & id_sets[b]:
                raise ValueError("document leakage across splits")
    return manifest
