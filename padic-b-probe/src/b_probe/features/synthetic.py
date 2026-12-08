"""Toy pipeline validation, explicitly not evidence about real Transformer states."""

from pathlib import Path
import numpy as np
from b_probe.artifacts import digest, seal, write_json
from b_probe.data.splits import source_fingerprint
from b_probe.math.finite_ring import Ring


def make_synthetic_cache(output, seed=0, per_split=8, p=2, L=4, hidden_size=24):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'features').mkdir()
    ring = Ring(p, L)
    rng = np.random.default_rng(seed)
    teacher = rng.standard_normal((L*p, hidden_size))
    records = []
    for split in ('train', 'calibration', 'validation', 'test'):
        for s in range(per_split):
            n = min(L+1, 5)
            order = rng.permutation(n)
            depth_to_word = np.argsort(order)
            parents = [-1 if k == 0 else int(depth_to_word[k-1]) for k in order]
            forms = [f'{split}_{s}_{i}' for i in range(n)]
            text = ' '.join(forms)
            cursor, spans = 0, []
            for word in forms:
                spans.append([cursor, cursor+len(word)])
                cursor += len(word)+1
            row = {'id': f'{split}/{s}', 'document': f'{split}/doc{s//2}', 'split': split,
                   'forms': forms, 'lemmas': forms, 'upos': ['NOUN']*n, 'parents': parents,
                   'text': text, 'text_hash': __import__('hashlib').sha256(text.encode()).hexdigest(), 'spans': spans}
            codes = [p**int(k) if k < n-1 else 0 for k in order]
            digits = np.array([ring.digits(c) for c in codes])
            categorical = np.eye(p)[digits].reshape(n, -1)
            # Addresses are not stored; the probe sees only a shared mixed noisy
            # feature map. This is a representable TEACHER smoke, not an NLP corpus.
            features = categorical @ teacher + .01*rng.standard_normal((n, hidden_size))
            row['file'] = f'features/{digest(row["id"])[:24]}.npz'
            row['source_fingerprint'] = source_fingerprint(row)
            np.savez_compressed(output/row['file'], features=features.astype(np.float32)[None])
            records.append(row)
    write_json(output/'manifest.json', {'status': 'completed', 'model': 'SYNTHETIC-NOT-QWEN', 'revision': None,
              'pretrained': False, 'synthetic': True, 'hidden_size': hidden_size, 'layers': [0], 'seed': seed,
              'records': records, 'pooling': 'synthetic', 'teacher_p': p, 'teacher_L': L})
    seal(output)
    return output
