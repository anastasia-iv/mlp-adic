"""Verify checksums and completeness of recorded experiment directories."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*")
    args = parser.parse_args()
    paths = args.runs or sorted(path.parent for path in Path("results").glob("*/checksums.json"))
    if not paths:
        raise ValueError("no completed runs found")
    checked = 0
    for run in paths:
        checksums = json.loads((run / "checksums.json").read_text())
        actual_files = {str(path.relative_to(run)) for path in run.rglob("*") if path.is_file() and path.name != "checksums.json"}
        if set(checksums) != actual_files:
            raise ValueError(f"file list differs in {run}")
        for name, expected in checksums.items():
            path = run / name
            if path.resolve().is_relative_to(run.resolve()) is False:
                raise ValueError("checksum path escapes run directory")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"checksum mismatch: {path}")
            checked += 1
        for required in ("config.yaml", "git_commit.txt", "environment.json", "source_manifest.json", "dataset_manifest.json", "metrics.jsonl", "final_metrics.json"):
            if required not in checksums:
                raise ValueError(f"missing required artifact: {run / required}")
    print(f"Verified {checked} checksums across {len(paths)} completed runs.")


if __name__ == "__main__":
    main()
