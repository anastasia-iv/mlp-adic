"""Fail-closed experiment entry points. Run from padic-kv-codec/."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import torch
import yaml
from .artifacts import (
    ROOT,
    environment,
    source_hash,
    read_json,
    write_json,
    sha,
    verify,
    require_math,
)


def config_file(path):
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError("configuration must be a mapping")
    return value


def overrides(config, items):
    for item in items:
        key, value = item.split("=", 1)
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = yaml.safe_load(value)
    return config


def verify_math(output, include_cuda=False):
    import transformers

    if transformers.__version__ != "5.3.0":
        raise ValueError(
            "full acceptance gate requires qwen extra with Transformers 5.3.0"
        )
    if include_cuda and not torch.cuda.is_available():
        raise ValueError("--cuda explicitly requested but CUDA is unavailable")
    before = source_hash()
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-ra",
        "--tb=short",
        str(ROOT / "tests"),
    ]
    env = dict(os.environ)
    if not include_cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="ckv-acceptance-") as temporary:
        report = Path(temporary) / "junit.xml"
        result = subprocess.run([*command, f"--junitxml={report}"], cwd=ROOT, env=env)
        suites = (
            ET.parse(report).getroot().findall("testsuite") if report.exists() else []
        )
        counts = {
            key: sum(int(s.get(key, 0)) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
    if result.returncode or source_hash() != before:
        raise RuntimeError(
            "C-E0 failed or sources changed while testing; no certificate issued"
        )
    write_json(
        output,
        {
            "status": "passed",
            "source_hash": before,
            "torch": str(torch.__version__),
            "test_counts": counts,
            "command": command,
            "cuda_requested": include_cuda,
            "test_CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES"),
            "environment": environment("cuda:0" if include_cuda else "cpu"),
            "scope": "independent oracle, exact packing, bounded decoder, local attention and tiny RANDOM Qwen API tests; NOT pretrained quality results",
        },
    )


def preflight(config, certificate, device, action):
    require_math(certificate, device)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("requested CUDA unavailable; no silent CPU fallback")
    assets = {}
    for key in ("capture", "corpus", "bank"):
        if config.get(key):
            assets[key] = verify(config[key])
    if config.get("policy"):
        p = read_json(config["policy"])
        assets["policy"] = sha(config["policy"])
        metadata = Path(config["policy"]).parent / p["metadata_file"]
        if sha(metadata) != p["metadata_sha256"]:
            raise ValueError("policy metadata corrupt")
    if action == "ruler":
        from .ruler import load_tasks

        assets["tasks"] = len(load_tasks(config["tasks"]))
    if action in ("capture", "nll", "generate", "ruler"):
        import transformers
        from huggingface_hub import snapshot_download

        if transformers.__version__ != "5.3.0":
            raise ValueError("Transformers 5.3.0 required")
        snapshot = Path(
            snapshot_download(
                config["model"], revision=config["revision"], local_files_only=True
            )
        )
        if not (snapshot / "config.json").is_file() or not list(
            snapshot.glob("*.safetensors")
        ):
            raise ValueError(
                "model weights not cached: download explicitly before dry-run"
            )
        from transformers import AutoConfig, AutoTokenizer

        model_config = AutoConfig.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        if model_config.model_type != "qwen2" or getattr(
            model_config, "use_sliding_window", False
        ):
            raise ValueError("unsupported model cache")
    if action in (
        "fit",
        "offline",
        "allocate",
        "nll",
        "generate",
        "ruler",
    ) and config.get("bank"):
        from .bank import load_bank

        load_bank(config["bank"], "cpu", config.get("k"), config.get("policy"))
    if action == "fit":
        from .codecs import make_codec

        manifest = read_json(Path(config["capture"]) / "manifest.json")
        cfg = dict(config["codec"])
        if cfg.get("C") == "train_max_norm":
            cfg["C"] = 1.0
        make_codec(cfg, manifest["head_dim"])
        if not {"train", "validation"} <= {r["split"] for r in manifest["records"]}:
            raise ValueError("fit requires train and validation capture records")
    return {
        "status": "preflight_passed",
        "action": action,
        "training_performed": False,
        "assets": list(assets),
        "device": device,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--output", default="runs/math.json")
    p.add_argument("--cuda", action="store_true")
    p = sub.add_parser("prepare")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    for action in ("capture", "fit", "offline", "nll", "generate", "allocate", "ruler"):
        p = sub.add_parser(action)
        p.add_argument("--config", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--certificate", default="runs/math.json")
        p.add_argument("--device", default="cpu")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--allow-download", action="store_true")
        p.add_argument("--set", action="append", default=[], metavar="KEY=YAML")
        if action == "fit":
            p.add_argument("--resume", action="store_true")
    p = sub.add_parser("freeze")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=YAML")
    p = sub.add_parser("aggregate")
    p.add_argument("runs", nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("baseline-status")
    p = sub.add_parser("conditional")
    p.add_argument("stage", choices=["mla", "kernels"])
    args = parser.parse_args(argv)
    if args.action == "verify":
        verify_math(args.output, args.cuda)
        print(f"C-E0 passed: {args.output}")
        return
    if args.action == "prepare":
        from .data import prepare

        records = [
            json.loads(line)
            for line in Path(args.input).read_text().splitlines()
            if line.strip()
        ]
        prepare(
            records,
            args.output,
            {
                "input_sha256": sha(args.input),
                "format": "local document JSONL; license responsibility of data provider",
            },
        )
        print(args.output)
        return
    if args.action == "freeze":
        from .evaluation import evaluation_identity

        config = overrides(config_file(args.config), args.set)
        if config.get("split", "validation") != "validation":
            raise ValueError("freeze validation choices before test")
        if Path(args.output).exists():
            raise FileExistsError("refuse to overwrite frozen selection")
        write_json(
            args.output,
            {
                "status": "frozen_before_test",
                "evaluation_identity": evaluation_identity(config),
                "config": config,
            },
        )
        print(args.output)
        return
    if args.action == "aggregate":
        from .statistics import aggregate

        aggregate(args.runs, args.output, args.seed)
        print(args.output)
        return
    if args.action == "baseline-status":
        from .registry import BASELINES

        print(json.dumps(BASELINES, ensure_ascii=False, indent=2))
        return
    if args.action == "conditional":
        raise RuntimeError(
            {
                "mla": "C-E6 blocked: no validated true-MLA model adapter. Qwen GQA is not MLA.",
                "kernels": "C-E7 gated: no pretrained Pareto signal yet; no optimized kernel is claimed.",
            }[args.stage]
        )
    config = overrides(config_file(args.config), args.set)
    if args.dry_run:
        print(
            json.dumps(
                preflight(config, args.certificate, args.device, args.action), indent=2
            )
        )
        return
    if args.action == "capture":
        from .capture import capture

        result = capture(
            config, args.output, args.certificate, args.device, args.allow_download
        )
    elif args.action == "fit":
        from .bank import fit_bank

        result = fit_bank(
            config, args.output, args.certificate, args.device, args.resume
        )
    elif args.action == "offline":
        from .evaluation import offline

        result = offline(config, args.output, args.certificate, args.device)
    elif args.action == "allocate":
        from .allocation import fit_allocation

        result = fit_allocation(config, args.output, args.certificate, args.device)
    elif args.action == "ruler":
        from .ruler import run_ruler

        result = run_ruler(
            config, args.output, args.certificate, args.device, args.allow_download
        )
    else:
        from .inference import run_nll, run_generation

        function = run_nll if args.action == "nll" else run_generation
        result = function(
            config, args.output, args.certificate, args.device, args.allow_download
        )
    print(result)


if __name__ == "__main__":
    main()
