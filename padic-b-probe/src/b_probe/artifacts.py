"""Local artifacts; refuse silent overwrite and bind certificates to source."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False keeps null/undefined metrics explicit, JSON interoperable.
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def source_hash():
    files = sorted(p for directory in ('src', 'tests', 'scripts') for p in (ROOT/directory).rglob('*.py'))
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in files})


def environment():
    import torch
    versions = {}
    for package in ('torch', 'numpy', 'PyYAML', 'transformers', 'tokenizers', 'pytest'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return {'python': sys.version, 'platform': platform.platform(), 'versions': versions,
            'torch_runtime':str(torch.__version__), 'cuda_build':torch.version.cuda,
            'git_commit': commit.stdout.strip(), 'source_hash': source_hash(),
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}


def require_math(path):
    import torch
    cert = read_json(path)
    if cert.get('status') != 'passed' or cert.get('source_hash') != source_hash():
        raise ValueError('missing/stale P0 certificate: rerun scripts/verify_math.py')
    if cert.get('torch') != str(torch.__version__):
        raise ValueError('torch changed since P0: rerun verification in this environment')
    return cert


def verify_checksums(directory):
    directory = Path(directory)
    checksums = read_json(directory/'checksums.json')
    for name, expected in checksums.items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256(path) != expected:
            raise ValueError(f'checksum mismatch or unsafe path: {name}')
    return checksums


def seal(directory):
    directory = Path(directory)
    write_json(directory/'checksums.json', {str(p.relative_to(directory)): sha256(p) for p in sorted(directory.rglob('*'))
                                          if p.is_file() and p.name != 'checksums.json'})
