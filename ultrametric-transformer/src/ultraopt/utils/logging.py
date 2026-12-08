from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
from .environment import environment


def jsonable(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False, sort_keys=True)+"\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint():
    root = Path(__file__).resolve().parents[3]
    paths = list((root/"src").rglob("*.py"))+list((root/"scripts").glob("*.py"))
    paths += [root/name for name in ("pyproject.toml", "constraints-tested.txt", "reports/source_audit.json")]
    return hashlib.sha256("\n".join(str(p.relative_to(root))+":"+sha(p) for p in sorted(paths)).encode()).hexdigest()


class Run:
    def __init__(self, cfg, device, root="runs", kind="train"):
        self.path = Path(root)/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+kind+"-"+uuid.uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        self.manifest = {"config": asdict(cfg), "environment": environment(device), "source_sha": fingerprint(), "status": "running", "kind": kind}
        write_json(self.path/"manifest.json", self.manifest)

    def log(self, row):
        with (self.path/"metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(jsonable(row), allow_nan=False)+"\n")

    def finish(self, result, error=None, status=None):
        self.manifest["status"] = "failed" if error else status or "completed"
        if error:
            self.manifest["error"] = repr(error)
        write_json(self.path/"results.json", result)
        write_json(self.path/"manifest.json", self.manifest)
        write_json(self.path/"checksums.json", {str(p.relative_to(self.path)): sha(p) for p in sorted(self.path.rglob("*")) if p.is_file() and p.name != "checksums.json"})
