"""Prepare pinned local UD checkout; no implicit network download."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
from _common import ROOT
from b_probe.artifacts import seal, sha256, write_json
from b_probe.data.ud_conllu import parse_conllu
from b_probe.data.splits import isolate_splits

UD_REVISION = '6b021622f3ab7902730f313fa5955a8b8cdd52b8'  # r2.19; verified 2026-12-08, NOT mutable master


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--revision', default=UD_REVISION)
    parser.add_argument('--output', type=Path, default=Path('data/ud-ewt-r2.19'))
    args = parser.parse_args()
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.checkout, text=True).strip()
    if actual != args.revision or len(actual) != 40:
        raise ValueError('checkout HEAD does not equal requested pinned revision')
    rows, exclusions, sources = [], {}, {}
    for split, filename in [('train','train'), ('validation','dev'), ('test','test')]:
        path = args.checkout/f'en_ewt-ud-{filename}.conllu'
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', path.name], cwd=args.checkout, text=True)
        if dirty:
            raise ValueError('UD source has local changes')
        records, excluded = parse_conllu(path, split)
        rows.extend(records)
        exclusions[split] = excluded
        sources[path.name] = sha256(path)
    records, removed = isolate_splits(rows)
    if set(Counter(r['split'] for r in records)) != {'train', 'calibration', 'validation', 'test'}:
        raise ValueError('empty required split after document isolation')
    args.output.mkdir(parents=True, exist_ok=False)
    license_path = args.checkout/'LICENSE.txt'
    sources['LICENSE.txt'] = sha256(license_path)
    (args.output/'UD_LICENSE.txt').write_bytes(license_path.read_bytes())
    write_json(args.output/'manifest.json', {'status': 'completed', 'dataset': 'UD English-EWT',
              'revision': actual, 'release': 'r2.19' if actual == UD_REVISION else 'explicit custom revision',
              'source': 'https://github.com/UniversalDependencies/UD_English-EWT', 'license': 'CC-BY-SA-4.0',
              'source_hashes': sources, 'exclusions': exclusions, 'cross_split_removed': removed,
              'counts': dict(Counter(r['split'] for r in records)), 'records': records})
    seal(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
