import argparse
from pathlib import Path
from _common import load_config
from b_probe.artifacts import environment, require_math, seal, write_json
from b_probe.data.controls import TypeControl, transform_features
from b_probe.diagnostics.geometry import geometry_metrics
from b_probe.features.cache import FeatureCache
from b_probe.features.train_only_normalizer import TrainNormalizer
from b_probe.stats.metrics import aggregate_rows


def main():
    parser = argparse.ArgumentParser(description='P2 unsupervised geometry on calibration (no gold labels in diagnostics)')
    parser.add_argument('--config', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--math-certificate', required=True)
    args = parser.parse_args()
    require_math(args.math_certificate)
    config = load_config(args.config)
    cache = FeatureCache(args.cache)
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for layer in config.get('layers') or cache.manifest['layers']:
        train = cache.load('train',layer)
        calibration = cache.load('calibration',layer)
        for seed in config['seeds']:
            types = TypeControl([r for r,_ in train],2,8,seed)
            for control in config['representations']:
                # Normalize true training features ONCE for all same-dimensional
                # random/shuffle controls; refitting each random test cloud hides
                # the very scale/concentration confound being measured.
                normalizer = TrainNormalizer(config['normalization']).fit(
                    (transform_features(x,r,'position' if control=='position' else 'hidden',seed,types),'train') for r,x in train)
                for record,features in calibration:
                    if not config['min_words'] <= len(features) <= config['max_words']:
                        continue
                    x = transform_features(features,record,control,seed,types)
                    if control == 'random':
                        # Diagonal-moment-matched Gaussian null in RAW feature
                        # coordinates; standardization then yields isotropic noise.
                        x = normalizer.mean+normalizer.std*x
                    x = normalizer.transform(x)
                    result = geometry_metrics(x,config['method'],config['max_triplets'],seed)
                    rows.append(dict(result,id=record['id'],document=record['document'],layer=layer,seed=seed,control=control))
    summaries = []
    for layer in sorted({r['layer'] for r in rows}):
        for seed in config['seeds']:
            for control in config['representations']:
                group = [r for r in rows if (r['layer'],r['seed'],r['control']) == (layer,seed,control)]
                summaries.append({'layer':layer,'seed':seed,'control':control,'aggregate':aggregate_rows(group)})
    write_json(args.output/'metrics.json',{'sentences':rows,'summaries':summaries})
    write_json(args.output/'manifest.json',{'config':config,'cache_fingerprint':cache.fingerprint,
              'split':'calibration','status':'completed','environment':environment()})
    seal(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
