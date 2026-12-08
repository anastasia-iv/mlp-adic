from dataclasses import replace
import pytest
from conftest import Tokenizer
from ultraopt.config import Config
from ultraopt.data.fineweb import prepare_from_documents
from ultraopt.data.manifests import verify_cache


def make_cache(tmp_path):
    cfg = Config(data_dir=str(tmp_path/"cache"), model_revision="a"*40, data_revision="b"*40,
                 layers=[0], sequence_length=8, calibration_examples=4, precision="fp32", token_budget=23,
                 warmup_tokens=0, batch_size=1, accumulation=2, eval_interval=1, checkpoint_interval=1,
                 calibration_interval=2, diagnostic_checkpoints=[0, 1, 2], gradient_checkpointing=False)
    docs = [{"id": str(i), "text": f"Independent document number {i}."} for i in range(500)]
    prepare_from_documents(cfg, Tokenizer(), docs, {"train": 8, "calibration": 4, "validation": 2, "test": 2}, 500)
    return cfg


def test_disjoint_reproducible_immutable(tmp_path):
    cfg = make_cache(tmp_path)
    first = verify_cache(cfg.data_dir)
    other = replace(cfg, data_dir=str(tmp_path/"other"))
    docs = [{"id": str(i), "text": f"Independent document number {i}."} for i in range(500)]
    second = prepare_from_documents(other, Tokenizer(), docs, {"train": 8, "calibration": 4, "validation": 2, "test": 2}, 500)
    assert first["splits"] == second["splits"] and first["files"] == second["files"]
    from pathlib import Path
    with (Path(cfg.data_dir)/"train.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        verify_cache(cfg.data_dir)


@pytest.mark.parametrize("damage", ["missing_split", "missing_hash", "short_ids", "tokenizer_hash"])
def test_incomplete_manifests_rejected(tmp_path, damage):
    import json
    from pathlib import Path
    cfg = make_cache(tmp_path)
    path = Path(cfg.data_dir)/"manifest.json"
    manifest = json.loads(path.read_text())
    if damage == "missing_split":
        del manifest["splits"]["test"]
    elif damage == "missing_hash":
        del manifest["files"]["test.pt"]
    elif damage == "short_ids":
        manifest["splits"]["calibration"]["document_ids"].pop()
    else:
        manifest["tokenizer_sha256"] = "0"*64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_cache(cfg.data_dir)


def test_cache_tensor_counts_checked(tmp_path):
    import json
    from pathlib import Path
    from ultraopt.data.packing import load_split
    cfg = make_cache(tmp_path)
    path = Path(cfg.data_dir)/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest["splits"]["train"]["loss_tokens"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="token-count"):
        load_split(cfg.data_dir, "train")
