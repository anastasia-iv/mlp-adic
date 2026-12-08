"""Opt-in network verification of pinned upstream files; never executes them."""

import argparse
import hashlib
from pathlib import Path
import urllib.request
from _common import ROOT
from b_probe.artifacts import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    pinned = read_json(ROOT/'docs/source_audit.json')
    results = []
    for row in pinned['files']:
        actual = hashlib.sha256(urllib.request.urlopen(row['url'],timeout=30).read()).hexdigest()
        if actual != row['sha256']:
            raise ValueError(f'upstream source changed: {row["url"]}')
        results.append(dict(row,verified=True))
    write_json(args.output,{'files':results,'note':'Source verification only; not external baseline numerical parity'})
    print(args.output)


if __name__ == '__main__':
    main()
