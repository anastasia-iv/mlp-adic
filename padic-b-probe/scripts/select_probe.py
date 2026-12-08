import argparse
from _common import ROOT
from b_probe.training.train import select_runs

parser = argparse.ArgumentParser(description='Immutable validation-only selection within ONE method/control/seed')
parser.add_argument('runs', nargs='+')
parser.add_argument('--output', required=True)
args = parser.parse_args()
print(select_runs(args.runs, args.output)['selected']['run'])
