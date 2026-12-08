"""Per-layer, per-K/V, per-head training and sealed frozen artifacts."""

from pathlib import Path
import time
import torch
from .artifacts import digest, new_run, read_json, write_json, seal, verify
from .capture import load_capture
from .codecs import make_codec
from .cache import CodecBank
from .fitting import fit_codec


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def head_samples(samples, layer, kind, head, limit, seed):
    values = torch.cat(
        [s["layers"][str(layer)][kind][0, head].float() for _, s in samples]
    )
    if limit is not None and len(values) > limit:
        values = values[
            torch.randperm(len(values), generator=torch.Generator().manual_seed(seed))[
                :limit
            ]
        ]
    return values


def fit_bank(config, output, certificate, device="cpu", resume=False):
    output = Path(output)
    identity = digest(
        {"config": config, "capture": verify(config["capture"]), "device": str(device)}
    )
    if resume:
        from .artifacts import require_math

        require_math(certificate, device)
        if read_json(output / "identity.json")["identity"] != identity or read_json(
            output / "math_certificate.json"
        ) != read_json(certificate):
            raise ValueError("resume data/config/source certificate mismatch")
    else:
        new_run(output, config, device, certificate)
        write_json(output / "identity.json", {"identity": identity})
    manifest, train = load_capture(config["capture"], "train")
    _, validation = load_capture(config["capture"], "validation")
    codecs, definitions, logs = {}, {}, {}
    start = time.perf_counter()
    for layer in manifest["layers"]:
        for kind in ("K", "V"):
            for head in range(manifest["kv_heads"]):
                key = CodecBank.key(layer, kind, head)
                cfg = dict(config["codec"])
                seed = config.get("seed", 0)
                x = head_samples(
                    train, layer, kind, head, config.get("max_train_vectors"), seed
                ).to(device)
                v = head_samples(
                    validation,
                    layer,
                    kind,
                    head,
                    config.get("max_validation_vectors"),
                    seed,
                ).to(device)
                if cfg.get("C") == "train_max_norm":
                    # This scale controls decoder norms, not a reconstruction certificate.
                    cfg["C"] = float(torch.linalg.vector_norm(x, dim=-1).max())
                torch.manual_seed(seed)
                codec = make_codec(cfg, manifest["head_dim"]).to(device)
                checkpoint = output / f"resume_{key.replace(':', '_')}.pt"
                previous = (
                    torch.load(checkpoint, map_location=device, weights_only=True)
                    if resume and checkpoint.exists()
                    else None
                )
                if previous is not None and previous["identity"] != identity:
                    raise ValueError("checkpoint data identity mismatch")

                def save(state):
                    atomic_save({"identity": identity, "state": state}, checkpoint)

                result = fit_codec(
                    codec,
                    x,
                    v,
                    seed=seed,
                    **config.get("fitting", {}),
                    state=None if previous is None else previous["state"],
                    checkpoint_callback=save,
                )
                codecs[key] = codec.cpu().state_dict()
                definitions[key] = cfg
                logs[key] = {
                    "steps": result["steps"],
                    "history": result["history"],
                    "train_vectors": len(x),
                    "validation_vectors": len(v),
                }
    atomic_save(codecs, output / "codecs.pt")
    write_json(
        output / "manifest.json",
        {
            "status": "completed",
            "model": manifest["model"],
            "revision": manifest["revision"],
            "dtype": manifest["dtype"],
            "head_dim": manifest["head_dim"],
            "layers": manifest["layers"],
            "kv_heads": manifest["kv_heads"],
            "num_layers": manifest["num_layers"],
            "query_heads": manifest["query_heads"],
            "definitions": definitions,
            "capture_checksums": verify(config["capture"]),
            "training_identity": identity,
            "source_config": config,
            "corpus_checksums": manifest["corpus_checksums"],
            "fit_seconds": time.perf_counter() - start,
            "logs": logs,
        },
    )
    # Resume checkpoints are retained and checksummed, but are NOT resident inference memory.
    seal(output)
    return output


def load_bank(directory, device="cpu", k=None, policy=None):
    directory = Path(directory)
    verify(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("incomplete codec bank")
    state = torch.load(directory / "codecs.pt", map_location="cpu", weights_only=True)
    codecs = {}
    for key, cfg in manifest["definitions"].items():
        codec = make_codec(cfg, manifest["head_dim"])
        codec.load_state_dict(state[key], strict=True)
        codecs[key] = codec
    levels = {key: codec.ring.L if k is None else k for key, codec in codecs.items()}
    policy_tensors = []
    if policy is not None:
        policy_path = Path(policy)
        policy = read_json(policy_path)
        if (
            policy["bank_checksums"] != verify(directory)
            or policy["status"] != "frozen_calibration_policy"
        ):
            raise ValueError("allocation belongs to another bank or is not frozen")
        levels = policy["levels"]
        if set(levels) != set(codecs):
            raise ValueError("policy must define every selected K/V head")
        from .artifacts import sha

        metadata = policy_path.parent / policy["metadata_file"]
        if sha(metadata) != policy["metadata_sha256"]:
            raise ValueError("allocation metadata checksum mismatch")
        stored = torch.load(metadata, map_location=device, weights_only=True)
        expected = [levels[key] for key in sorted(levels)]
        if stored.dtype != torch.uint8 or stored.tolist() != expected:
            raise ValueError("serialized allocation levels mismatch")
        policy_tensors = [stored]
    for key, level in levels.items():
        codecs[key].ring.level(level)
        if (
            codecs[key].__class__.__name__ == "UniformPerToken"
            or not getattr(codecs[key], "progressive", True)
        ) and level != codecs[key].ring.L:
            raise ValueError(
                "uniform bits are separate fitted configurations, not progressive levels"
            )
    bank = CodecBank(codecs, levels)
    bank.policy_tensors = policy_tensors
    return manifest, bank.to(device)


def check_model_bank(model_config, bank_manifest):
    if (
        model_config["model"],
        model_config["revision"],
        model_config.get("dtype", "fp32"),
    ) != (bank_manifest["model"], bank_manifest["revision"], bank_manifest["dtype"]):
        raise ValueError("model/revision/dtype do not match captured codec training")
