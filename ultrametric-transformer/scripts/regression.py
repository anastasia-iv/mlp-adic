"""Opt-in REAL pretrained Qwen Stage-0 test; expensive, never runs during pytest."""
from _common import parser, config, print_json
from dataclasses import replace
from pathlib import Path
import torch
from ultraopt.train.engine import train
from ultraopt.models.loader import dry_plan
from ultraopt.utils.environment import environment
from ultraopt.utils.logging import write_json, fingerprint


def main():
    cli = parser(__doc__)
    cli.add_argument("--output", default="reports/results/stage0.json")
    args = cli.parse_args()
    cfg = replace(config(args), stage="regression", optimizer="adamw")
    if args.dry_run:
        print_json({"plan": dry_plan(cfg), "steps": "100 uninterrupted vs 50 + resumed-to-100; repeats FP32 and BF16"})
        return
    if torch.device(args.device).type != "cuda":
        cli.error("Stage-0 certificate requires CUDA; use pytest and verify_math.py for CPU regression")
    import subprocess
    import sys
    subprocess.run([sys.executable, "scripts/verify_math.py", "--device", args.device], check=True)
    rows = []
    for precision in ("fp32", "bf16"):
        current = replace(cfg, precision=precision, eval_interval=100, checkpoint_interval=100)
        full = train(current, args.device, stop_after_steps=100)
        partial = train(current, args.device, stop_after_steps=50)
        resumed = train(current, args.device, resume=partial["run_dir"]+"/last.pt", stop_after_steps=100)
        a = torch.load(full["run_dir"]+"/last.pt", weights_only=False, map_location="cpu")
        b = torch.load(resumed["run_dir"]+"/last.pt", weights_only=False, map_location="cpu")
        error = max(float((a["trainable"][name]-b["trainable"][name]).abs().max()) for name in a["trainable"])
        import json
        def last_validation(directory):
            events = [json.loads(line) for line in (Path(directory)/"metrics.jsonl").read_text().splitlines()]
            return [r["validation"]["nll"] for r in events if "validation" in r][-1]
        val_error = abs(last_validation(full["run_dir"])-last_validation(resumed["run_dir"]))
        rows.append({"precision": precision, "full": full, "resumed": resumed, "parameter_max_error": error,
                     "validation_nll_error": val_error, "passed": error <= 1e-6 and val_error <= 1e-6 and full["step"] == 100 and resumed["step"] == 100})
    from ultraopt.utils.logging import sha
    result = {"model_id": cfg.model_id, "model_revision": cfg.model_revision, "data_sha": sha(Path(cfg.data_dir)/"manifest.json"),
              "mode": cfg.mode, "layers": cfg.layers, "projections": cfg.projections,
              "source_sha": fingerprint(), "math_checks_passed": True, "passed": all(r["passed"] for r in rows),
              "environment": environment(args.device), "rows": rows, "note": "GPU repeatability tolerance 1e-6; this certificate requires actual CUDA FP32/BF16 runs"}
    if torch.device(args.device).type != "cuda":
        result["passed"] = False
    write_json(args.output, result)
    print_json(result)


if __name__ == "__main__":
    main()
