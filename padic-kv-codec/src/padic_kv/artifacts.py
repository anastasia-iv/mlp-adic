import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError
import torch

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def read_json(path):
    return json.loads(Path(path).read_text())


def source_hash():
    if (
        not (ROOT / "tests/reference/c_kv_math_oracle.py").is_file()
        or not (ROOT / "src/padic_kv/artifacts.py").is_file()
    ):
        raise ValueError(
            "experiment CLI requires the full source checkout (or editable install), not a standalone library wheel"
        )
    return digest(
        {
            str(p.relative_to(ROOT)): sha(p)
            for d in ("src", "tests", "scripts")
            for p in sorted((ROOT / d).rglob("*.py"))
        }
    )


def environment(device="cpu"):
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "source_hash": source_hash(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "packages": {},
    }
    result["numerics"] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }
    for package in ("transformers", "numpy", "PyYAML", "pytest", "datasets"):
        try:
            result["packages"][package] = version(package)
        except PackageNotFoundError:
            result["packages"][package] = None
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True
    )
    result["git_commit"] = git.stdout.strip()
    if str(device).startswith("cuda"):
        p = torch.cuda.get_device_properties(device)
        result.update(
            gpu_name=p.name, gpu_uuid=str(p.uuid), compute_capability=[p.major, p.minor]
        )
    return result


def require_math(path, device="cpu"):
    certificate = read_json(path)
    if (
        certificate.get("status") != "passed"
        or certificate.get("source_hash") != source_hash()
        or certificate.get("torch") != str(torch.__version__)
    ):
        raise ValueError("missing/stale C-E0 certificate: rerun verify_math.py")
    if str(device).startswith("cuda"):
        if not certificate.get("cuda_requested") or not torch.cuda.is_available():
            raise ValueError(
                "CUDA run requires passing verify_math.py --cuda on target GPU"
            )
        actual = str(torch.cuda.get_device_properties(device).uuid)
        if certificate.get("environment", {}).get("gpu_uuid") != actual:
            raise ValueError(
                "CUDA certificate belongs to a different physical GPU; rerun --cuda"
            )
    return certificate


def seal(directory):
    directory = Path(directory)
    write_json(
        directory / "checksums.json",
        {
            str(p.relative_to(directory)): sha(p)
            for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "checksums.json"
        },
    )


def verify(directory):
    directory = Path(directory)
    values = read_json(directory / "checksums.json")
    actual = {
        str(p.relative_to(directory))
        for p in directory.rglob("*")
        if p.is_file() and p.name != "checksums.json"
    }
    if not values or set(values) != actual:
        raise ValueError("artifact file inventory differs from sealed checksums")
    for name, value in values.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha(path) != value:
            raise ValueError(f"unsafe path/checksum mismatch: {name}")
    return values


def new_run(directory, config, device, certificate):
    require_math(certificate, device)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", config)
    write_json(directory / "environment.json", environment(device))
    write_json(directory / "math_certificate.json", read_json(certificate))
    return directory
