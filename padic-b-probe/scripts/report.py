import argparse
from pathlib import Path
from _common import ROOT
from b_probe.artifacts import read_json, verify_checksums, write_json
from b_probe.stats.bootstrap import paired_bootstrap


def load_run(path):
    path = Path(path)
    verify_checksums(path)
    manifest = read_json(path/'manifest.json')
    if not manifest['test_used'] or manifest['status'] != 'completed':
        raise ValueError('report requires completed final-test runs')
    return manifest, read_json(path/'final_test.json')


def main():
    parser = argparse.ArgumentParser(description='Sentence/document-paired comparison for one seed; no pooled-pair inference')
    parser.add_argument('--run', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--metric', default='depth_mae')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--unit', choices=['document','sentence'], default='document')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    a, left = load_run(args.run)
    b, right = load_run(args.baseline)
    ca, cb = a['identity']['config'], b['identity']['config']
    for key in ('seed','task','labels','rho','depth_cap','normalization','layer','p','L','rank','min_words','max_words','epochs'):
        if ca[key] != cb[key]:
            raise ValueError(f'not a matched comparison: {key}')
    if a['identity']['cache_fingerprint'] != b['identity']['cache_fingerprint']:
        raise ValueError('use identical feature cache for matched probe comparisons')
    result = paired_bootstrap(left['sentences'],right['sentences'],args.metric,seed=args.seed,unit=args.unit)
    result.update(parameters=[a['parameters'],b['parameters']],
                  exactly_parameter_matched=a['parameters']==b['parameters'],
                  training_seconds=[a['training_seconds'],b['training_seconds']],
                  note='One seed only; report >=5 seed variance separately. Lower depth_mae/mse is better. No automatic H1/B-Op go decision.')
    write_json(args.output,result)
    print(args.output)


if __name__ == '__main__':
    main()
