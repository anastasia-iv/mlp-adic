import argparse
from pathlib import Path
from _common import load_config
from b_probe.artifacts import require_math, seal, write_json
from b_probe.baselines.fixed import fixed_distance
from b_probe.features.cache import FeatureCache
from b_probe.math.tree_targets import tree_to_targets
from b_probe.stats.metrics import aggregate_rows, hierarchy_metrics
from b_probe.training.config import validate_config


def main():
    parser = argparse.ArgumentParser(description='Fixed no-fit tree/address baselines, calibration or validation ONLY')
    parser.add_argument('--config',required=True)
    parser.add_argument('--cache',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--math-certificate',required=True)
    parser.add_argument('--split',choices=['calibration','validation'],default='calibration')
    args = parser.parse_args()
    require_math(args.math_certificate)
    config = validate_config(load_config(args.config))
    cache = FeatureCache(args.cache)
    rows = []
    for r,x in cache.load(args.split,config['layer']):
        if not config['min_words'] <= len(x) <= config['max_words']:
            continue
        gold = tree_to_targets(r['parents'],config['rho'])
        for method in ('random_addresses','balanced_contiguous','balanced_random'):
            pred,depth = fixed_distance(len(x),config['p'],config['L'],config['rho'],method,config['seed'],r['id'])
            result = hierarchy_metrics(pred,gold['cophenetic'],depth,gold['lca_depth'],config['L'],seed=config['seed'],depth_cap=config['depth_cap'])
            rows.append(dict(result,id=r['id'],document=r['document'],method=method))
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'metrics.json',{'sentences':rows,
              'aggregate':{m:aggregate_rows([r for r in rows if r['method']==m]) for m in {r['method'] for r in rows}},
              'note':'Zero trainable parameters; calibration/validation diagnostics, not confirmatory held-out controls'})
    seal(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
