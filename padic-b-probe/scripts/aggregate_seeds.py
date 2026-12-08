import argparse
from pathlib import Path
import numpy as np
from _common import ROOT
from b_probe.artifacts import read_json, verify_checksums, write_json


def main():
    parser = argparse.ArgumentParser(description='Aggregate all independent seeds of ONE locked configuration')
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--output',required=True)
    parser.add_argument('--screening',action='store_true')
    args = parser.parse_args()
    identities, values, seeds, sample_ids = [],[],[],None
    for path in map(Path,args.runs):
        verify_checksums(path)
        manifest, result = read_json(path/'manifest.json'),read_json(path/'final_test.json')
        config = dict(manifest['identity']['config'])
        seeds.append(config.pop('seed'))
        identities.append((config,manifest['identity']['cache_fingerprint']))
        ids = sorted(r['id'] for r in result['sentences'])
        if sample_ids is not None and ids != sample_ids:
            raise ValueError('different held-out samples across seeds')
        sample_ids = ids
        values.append(result['aggregate'][config['primary']]['mean'])
    if len(set(seeds)) != len(seeds) or any(x != identities[0] for x in identities):
        raise ValueError('duplicate seeds or unlocked configuration/cache')
    if len(seeds) < (3 if args.screening else 5):
        raise ValueError('need >=3 screening or >=5 confirmation seeds; no favorable seed selection')
    write_json(args.output,{'seeds':seeds,'values':values,'mean':float(np.mean(values)),
                           'seed_std':float(np.std(values,ddof=1)), 'test_sentences':len(sample_ids),
                           'scope':'seed-level dispersion, not an iid-pair confidence interval'})
    print(args.output)


if __name__ == '__main__':
    main()
