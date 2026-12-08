"""Thin entry point; identical to python -m padic_kv.cli aggregate."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padic_kv.cli import main

if __name__ == "__main__":
    main(["aggregate", *sys.argv[1:]])
