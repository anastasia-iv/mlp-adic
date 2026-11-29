from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    versions = {}
    for name in ("torch", "numpy", "matplotlib", "PyYAML", "native-padic-networks"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "versions": versions, "backend": "exact_cpu", "dtype": "python.int (arbitrary precision)",
            "native_arithmetic_forward": True, "native_mathematical_optimizer": False,
            "optimizer_kind": "discrete residue search", "timezone": "Europe/Moscow"}


def git_output(*args):
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unavailable"


class RunArtifacts:
    def __init__(self, tag, config, root="results"):
        stamp = datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y%m%d_%H%M%S_%f")
        self.path = Path(root) / f"{stamp}_{tag}"
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "models").mkdir()
        (self.path / "figures").mkdir()
        # JSON is a subset of YAML 1.2, so parsing needs no PyYAML dependency.
        write_json(self.path / "config.yaml", config)
        write_json(self.path / "environment.json", environment())
        (self.path / "git_commit.txt").write_text(git_output("rev-parse", "HEAD") + "\n")
        write_json(self.path / "git_state.json", {"branch": git_output("branch", "--show-current"),
                                                   "status": git_output("status", "--short")})
        source_root = Path(__file__).resolve().parents[3]
        source_hashes = {str(path.relative_to(source_root)): file_sha256(path)
                         for folder in ("src", "configs", "scripts", "tests", "docs")
                         for path in sorted((source_root / folder).rglob("*"))
                         if path.is_file() and "__pycache__" not in path.parts}
        for name in ("README.md", "pyproject.toml"):
            if (source_root / name).exists():
                source_hashes[name] = file_sha256(source_root / name)
        write_json(self.path / "source_manifest.json", source_hashes)

    def log(self, metric):
        with (self.path / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metric, allow_nan=False) + "\n")

    def finish(self, metrics, manifest):
        write_json(self.path / "final_metrics.json", metrics)
        write_json(self.path / "dataset_manifest.json", manifest)
        checksums = {str(path.relative_to(self.path)): file_sha256(path)
                     for path in sorted(self.path.rglob("*")) if path.is_file() and path.name != "checksums.json"}
        write_json(self.path / "checksums.json", checksums)
        return self.path
