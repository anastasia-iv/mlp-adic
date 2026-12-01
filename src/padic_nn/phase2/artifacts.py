"""Stage II manifests and fail-closed G0 validation."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

from . import BASELINE


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True)+"\n")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def source_fingerprint():
    root = Path(__file__).resolve().parents[3]
    files = sorted((root/"src"/"padic_nn").rglob("*.py"))
    return hashlib.sha256("\n".join(f"{p.relative_to(root)}:{hashlib.sha256(p.read_bytes()).hexdigest()}"
                                    for p in files).encode()).hexdigest()


def environment(device="cpu"):
    import torch
    packages = {}
    for name in ("torch", "triton", "numpy", "PyYAML", "nvidia-cublas-cu12", "nvidia-cublas-cu13"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    info = {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "torch_cuda_build": torch.version.cuda, "device": str(device),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cublas_version_source": "installed wheel metadata, not a runtime API version query"}
    if torch.device(device).type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = {key: str(getattr(props, key, None)) for key in
                       ("name", "uuid", "major", "minor", "total_memory", "multi_processor_count")}
        try:
            info["driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            info["driver"] = "unavailable"
    return info


def validate_certificate(path, q, backend, device):
    cert = json.loads(Path(path).read_text())
    if not str(device).startswith("cuda"):
        raise ValueError("GPU certificate cannot authorize a CPU experiment")
    if cert.get("status") != "passed" or cert.get("mismatches") != 0 or cert.get("device_type") != "cuda":
        raise ValueError("not a passing CUDA correctness certificate")
    if cert.get("source_fingerprint") != source_fingerprint():
        raise ValueError("source changed since G0; recertify")
    if q not in cert.get("tested_moduli", {}).get(backend, []):
        raise ValueError("this backend/modulus was not certified")
    current = environment(device)
    old = cert["environment"]
    if old.get("gpu") != current.get("gpu") or old["packages"] != current["packages"] or old["torch_cuda_build"] != current["torch_cuda_build"] or old.get("driver") != current.get("driver"):
        raise ValueError("device/software changed since G0; recertify")
    return cert


class Run:
    def __init__(self, root, config, device):
        from datetime import datetime, timezone
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex[:8]
        self.path = Path(root)/self.id
        self.path.mkdir(parents=True, exist_ok=False)
        self.manifest = {"experiment_id": self.id, "baseline_sha": BASELINE, "git_sha": git("rev-parse", "HEAD"),
                         "git_status": git("status", "--porcelain"), "source_fingerprint": source_fingerprint(),
                         "environment": environment(device), "config": config, "status": "running"}
        dump(self.path/"manifest.json", self.manifest)
        import yaml
        (self.path/"config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))

    def finish(self, results):
        dump(self.path/"results.json", results)
        self.manifest["status"] = "completed"
        dump(self.path/"manifest.json", self.manifest)
        dump(self.path/"checksums.json", {str(p.relative_to(self.path)): hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in sorted(self.path.rglob("*")) if p.is_file() and p.name != "checksums.json"})

    def fail(self, error):
        self.manifest.update(status="failed", error=repr(error))
        dump(self.path/"manifest.json", self.manifest)
