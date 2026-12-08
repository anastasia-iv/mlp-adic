from pathlib import Path
import numpy as np
from b_probe.artifacts import digest, read_json, verify_checksums
from b_probe.data.splits import assert_disjoint, source_fingerprint


class FeatureCache:
    def __init__(self, path):
        self.path = Path(path)
        self.checksums = verify_checksums(self.path)
        if 'manifest.json' not in self.checksums:
            raise ValueError('unsealed cache manifest')
        self.manifest = read_json(self.path/'manifest.json')
        if self.manifest.get('status') != 'completed':
            raise ValueError('cache extraction incomplete')
        if not self.manifest.get('synthetic') and 'tokenization_alignment.json' not in self.checksums:
            raise ValueError('real feature cache requires a sealed tokenizer alignment report')
        self.records = self.manifest['records']
        assert_disjoint(self.records)
        if len({r['id'] for r in self.records}) != len(self.records):
            raise ValueError('duplicate sentence ID')
        for r in self.records:
            if source_fingerprint(r) != r['source_fingerprint'] or r['file'] not in self.checksums:
                raise ValueError('unbound source metadata/features')
        self.fingerprint = digest(self.checksums)

    def load(self, split, layer):
        if layer not in self.manifest['layers']:
            raise ValueError('requested layer not extracted')
        index = self.manifest['layers'].index(layer)
        result = []
        for record in self.records:
            if record['split'] != split:
                continue
            with np.load(self.path/record['file'], allow_pickle=False) as archive:
                features = archive['features'][index].astype(np.float32)
            if features.shape != (len(record['forms']), self.manifest['hidden_size']) or not np.isfinite(features).all():
                raise ValueError('feature shape/finite check failed')
            result.append((record, features))
        if not result:
            raise ValueError(f'empty requested split {split}')
        return result
