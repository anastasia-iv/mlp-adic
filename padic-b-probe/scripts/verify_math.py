"""P0: tests run with CUDA masked; no model download or GPU initialization."""

import argparse
import os
import subprocess
import sys
from _common import ROOT
from b_probe.artifacts import environment, source_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/p0')
    args = parser.parse_args()
    output = ROOT/args.output
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    command = [sys.executable, '-m', 'pytest', '-q', '-ra', 'tests']
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    (output/'pytest.log').write_text(result.stdout+result.stderr)
    print(result.stdout, end='')
    print(result.stderr, file=sys.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)
    import torch
    write_json(output/'certificate.json', {'status': 'passed', 'source_hash': source_hash(), 'torch': torch.__version__,
                                         'command': command, 'environment': environment(),
                                         'scope': 'CPU mathematical and pipeline verification, NOT CUDA throughput/real Qwen results'})


if __name__ == '__main__':
    main()
