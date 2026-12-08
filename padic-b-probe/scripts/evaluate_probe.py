import argparse
from _common import ROOT
from b_probe.training.train import final_test

parser = argparse.ArgumentParser(description='Evaluate one preselected checkpoint on held-out test ONCE')
parser.add_argument('--selection', required=True)
parser.add_argument('--math-certificate', required=True)
parser.add_argument('--device', default='cuda:0')
args = parser.parse_args()
print(final_test(args.selection, args.math_certificate, args.device))
