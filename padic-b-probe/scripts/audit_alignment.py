"""CPU-only actual fast-tokenizer audit; does not load model weights."""

import argparse
from collections import Counter
from pathlib import Path
from _common import load_config
from b_probe.artifacts import read_json, verify_checksums, write_json
from b_probe.data.word_alignment import align_words
from b_probe.features.model_snapshot import resolve_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--tokenizer-cache')
    parser.add_argument('--allow-download',action='store_true')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    config = load_config(args.config)
    snapshot = resolve_snapshot(config,args.allow_download,cache_dir=args.tokenizer_cache)
    tokenizer = AutoTokenizer.from_pretrained(snapshot,use_fast=True,trust_remote_code=False,local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError('fast tokenizer required')
    verify_checksums(config['dataset'])
    manifest = read_json(Path(config['dataset'])/'manifest.json')
    counts, excluded, examples = Counter(),[],[]
    for row in manifest['records']:
        encoded = tokenizer(row['text'],add_special_tokens=False,return_offsets_mapping=True)
        try:
            groups = align_words(row['text'],row['spans'],encoded['offset_mapping'],encoded['attention_mask'])
        except ValueError as exc:
            excluded.append({'id':row['id'],'split':row['split'],'reason':str(exc)})
            continue
        counts[row['split']] += 1
        if len(examples) < 10:
            examples.append({'id':row['id'],'text':row['text'],'forms':row['forms'],'spans':row['spans'],'groups':groups})
    write_json(args.output,{'model':config['model'],'revision':config['revision'],'accepted':dict(counts),
                           'excluded':excluded,'manual_review_examples':examples,
                           'note':'Tokenizer audit only, no hidden extraction/GPU execution'})
    print(args.output)


if __name__ == '__main__':
    main()
