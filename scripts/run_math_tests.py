"""Run the mandatory CPU correctness suite without optional dependencies."""

from pathlib import Path
import argparse
import json
import sys
import time
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
suite = unittest.defaultTestLoader.discover(str(root / "tests"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--json-output", type=Path)
args = parser.parse_args()
started = time.perf_counter()
result = unittest.TextTestRunner(verbosity=2).run(suite)
if args.json_output:
    from padic_nn.utils.artifacts import git_output
    report = {"tests_run": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "skipped": [(str(test), reason) for test, reason in result.skipped],
              "successful": result.wasSuccessful(), "elapsed_seconds": time.perf_counter()-started,
              "git_commit": git_output("rev-parse", "HEAD"), "command": "python scripts/run_math_tests.py",
              "failure_details": [(str(test), detail) for test, detail in result.failures + result.errors]}
    args.json_output.write_text(json.dumps(report, indent=2) + "\n")
raise SystemExit(not result.wasSuccessful())
