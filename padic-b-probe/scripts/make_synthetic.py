import argparse
from _common import ROOT
from b_probe.features.synthetic import make_synthetic_cache

parser = argparse.ArgumentParser(description='CPU-only synthetic feature cache; not scientific Qwen evidence')
parser.add_argument('--output', required=True)
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
print(make_synthetic_cache(args.output, args.seed))
