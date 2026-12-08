from b_probe.artifacts import digest


def isolate_splits(records, calibration_fraction=0.2):
    """Preserve test first, then dev; remove earlier text/document overlaps.

    This uses only IDs/text, never gold labels. Calibration documents are a
    deterministic subset of the remaining official training partition.
    """
    if not 0 < calibration_fraction < 1:
        raise ValueError('calibration fraction must be in (0,1)')
    kept, seen_docs, seen_texts, seen_ids, removed = [], set(), set(), set(), []
    for split in ('test', 'validation', 'train'):
        rows = sorted((r for r in records if r['split'] == split),key=lambda r:(r['id'],r['text_hash']))
        current_docs = set()
        for record in rows:
            if record['document'] in seen_docs or record['text_hash'] in seen_texts or record['id'] in seen_ids:
                removed.append({'id': record['id'], 'reason': 'cross-split document or duplicate text/id'})
                continue
            current_docs.add(record['document'])
            seen_texts.add(record['text_hash'])
            seen_ids.add(record['id'])
            row = dict(record)
            if split == 'train' and int(digest(record['document'])[:8], 16)/2**32 < calibration_fraction:
                row['split'] = 'calibration'
            kept.append(row)
        seen_docs.update(current_docs)
    assert_disjoint(kept)
    return kept, removed


def assert_disjoint(records):
    for key in ('id', 'text_hash', 'document'):
        owner = {}
        for r in records:
            if r[key] in owner and owner[r[key]] != r['split']:
                raise ValueError(f'{key} leakage across splits')
            owner[r[key]] = r['split']


def source_fingerprint(record):
    return digest({key: record[key] for key in ('id', 'document', 'text_hash', 'forms', 'parents', 'spans', 'split')})
