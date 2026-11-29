"""Run correctness gates, then the predefined small architecture pilot."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(root / "configs/experiment_polynomial.yaml"))
    parser.add_argument("--output-root", default=str(root / "results"))
    args = parser.parse_args()
    subprocess.run([sys.executable, str(root / "scripts/run_math_tests.py")], check=True, cwd=root)
    sys.path.insert(0, str(root / "src"))
    import json
    from padic_nn.experiments.architecture_compare import run
    from padic_nn.models.parameterized import ModelSpace
    config = json.loads(Path(args.config).read_text())
    maximum_width = 3 if "product" in config["tasks"] else 1
    for family in config["families"]:
        if family == "polynomial" and maximum_width != 1:
            continue
        count = ModelSpace(family, maximum_width, config["width"], config["depth"]).parameter_count
        if count > 64:
            raise ValueError(f"{family} has {count} parameters; this digit-search pilot is capped at 64")
    run(config, args.output_root)


if __name__ == "__main__":
    main()
