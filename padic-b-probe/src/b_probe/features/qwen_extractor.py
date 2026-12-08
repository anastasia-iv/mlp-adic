"""Frozen extraction. One sentence per batch by default; optional audited batching."""

import re
import time
from pathlib import Path
import numpy as np
import torch

from b_probe.artifacts import digest, environment, read_json, require_math, seal, verify_checksums, write_json
from b_probe.data.splits import source_fingerprint
from b_probe.data.word_alignment import align_words
from b_probe.features.model_snapshot import resolve_snapshot


def selected_layers(block_count, count=7):
    return sorted(set(round(i*block_count/(count-1)) for i in range(count))) if count > 1 else [block_count]


@torch.no_grad()
def extract_batch(model, tokenizer, records, layers, device, pooling='last'):
    if pooling not in ('last', 'mean') or tokenizer.padding_side != 'right':
        raise ValueError('pooling last/mean; right padding required')
    encoded = tokenizer([r['text'] for r in records], return_tensors='pt', padding=True,
                        truncation=False, return_offsets_mapping=True, add_special_tokens=False)
    groups = [align_words(r['text'], r['spans'], offsets.tolist(), mask.tolist())
              for r, offsets, mask in zip(records, encoded['offset_mapping'], encoded['attention_mask'])]
    input_ids, mask = encoded['input_ids'].to(device), encoded['attention_mask'].to(device)
    position = (mask.long().cumsum(-1)-1).clamp_min(0)
    limit = model.config.max_position_embeddings
    if input_ids.shape[1] > limit:
        raise ValueError('sentence exceeds checkpoint context limit; no silent truncation')
    model.eval()
    hidden = model(input_ids=input_ids, attention_mask=mask, position_ids=position,
                   output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
    if len(hidden) != model.config.num_hidden_layers+1:
        raise ValueError('unexpected hidden-state convention: inspect installed Transformers')
    output = []
    for b, words in enumerate(groups):
        tensors = [torch.stack([hidden[layer][b, pieces[-1]] if pooling == 'last'
                               else hidden[layer][b, pieces].mean(0) for pieces in words]) for layer in layers]
        output.append(torch.stack(tensors).float().cpu().numpy())
    return output, groups


def extract(config, output, math_certificate, device, allow_download=False):
    require_math(math_certificate)
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    if not re.fullmatch('[0-9a-f]{40}', config['revision']):
        raise ValueError('immutable model revision SHA required')
    source = Path(config['dataset'])
    verify_checksums(source)
    dataset = read_json(source/'manifest.json')
    if dataset.get('status') != 'completed':
        raise ValueError('dataset preparation incomplete')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(config.get('seed', 0))
    if str(device).startswith('cuda'):
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    pretrained = not config.get('untrained', False)
    snapshot = resolve_snapshot(config,allow_download,weights=pretrained)
    model_args = {'local_files_only': True, 'trust_remote_code': False}
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, **model_args)
    if not tokenizer.is_fast:
        raise ValueError('fast tokenizer with character offsets required')
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if pretrained:
        model = AutoModel.from_pretrained(snapshot, torch_dtype=torch.float32,
                                         attn_implementation='eager', **model_args)
    else:
        model_config = AutoConfig.from_pretrained(snapshot, **model_args)
        model_config._attn_implementation = 'eager'
        model = AutoModel.from_config(model_config)
    if model.config.model_type != 'qwen2':
        raise ValueError('this causal extractor supports Qwen2 only; BERT requires a separate protocol')
    model.requires_grad_(False).eval().to(device)
    layers = config.get('layers') or selected_layers(model.config.num_hidden_layers)
    if not layers or any(not isinstance(i, int) or not 0 <= i <= model.config.num_hidden_layers for i in layers) or len(set(layers)) != len(layers):
        raise ValueError('invalid/repeated hidden layer index')
    records = dataset['records']
    # Hash sampling uses only source IDs, not labels, and is fixed before results.
    limit = config.get('max_sentences_per_split')
    if limit:
        records = [r for s in ('train', 'calibration', 'validation', 'test')
                   for r in sorted((x for x in records if x['split'] == s),
                                   key=lambda r:digest([config.get('seed',0),r['id']]))[:limit]]
    accepted, exclusions = [], []
    for record in records:
        tokenized = tokenizer(record['text'], return_offsets_mapping=True, add_special_tokens=False, truncation=False)
        try:
            align_words(record['text'], record['spans'], tokenized['offset_mapping'], tokenized['attention_mask'])
            if len(tokenized['input_ids']) > model.config.max_position_embeddings:
                raise ValueError('context limit exceeded')
        except ValueError as exc:
            exclusions.append({'id': record['id'], 'reason': str(exc)})
            continue
        accepted.append(record)
    records = accepted
    if {r['split'] for r in records} != {'train', 'calibration', 'validation', 'test'}:
        raise ValueError('empty required split after tokenizer exclusions')
    batch_size = config.get('batch_size', 1)
    if batch_size < 1:
        raise ValueError('batch size must be positive')
    manifest = {'status': 'running', 'model': config['model'], 'revision': config['revision'], 'pretrained': pretrained,
                'seed': config.get('seed', 0), 'num_hidden_layers': model.config.num_hidden_layers,
                'hidden_size': model.config.hidden_size, 'layers': layers, 'pooling': config.get('pooling', 'last'),
                'hidden_state_convention': 'HF tuple index 0=embedding; last=final norm; intermediate=block boundary. Verified by audit below.',
                'dataset_manifest': dataset, 'dataset_fingerprint': digest(read_json(source/'checksums.json')),
                'environment': environment(), 'extraction_config':config,
                'math_certificate':read_json(math_certificate), 'records': [], 'alignment_exclusions': exclusions,
                'requested_sentences': len(records)+len(exclusions)}
    write_json(output/'manifest.json', manifest)
    start = time.perf_counter()
    alignment = []
    (output/'features').mkdir()
    for start_index in range(0, len(records), batch_size):
        batch = records[start_index:start_index+batch_size]
        arrays, groups = extract_batch(model, tokenizer, batch, layers, device, manifest['pooling'])
        for record, features, word_groups in zip(batch, arrays, groups):
            row = dict(record)
            row['file'] = f'features/{digest(record["id"])[:24]}.npz'
            row['source_fingerprint'] = source_fingerprint(record)
            np.savez_compressed(output/row['file'], features=features)
            manifest['records'].append(row)
            alignment.append({'id': record['id'], 'words': len(word_groups), 'groups': word_groups, 'coverage': 1.})
    # Mandatory runtime audits on a training sample: right padding/batch invariance,
    # and future suffix cannot influence existing word positions.
    audit_record = next(r for r in records if r['split'] == 'train')
    alone, _ = extract_batch(model, tokenizer, [audit_record], layers, device, manifest['pooling'])
    audit_other = dict(audit_record, text=audit_record['text']+' Additional context.',
                       spans=audit_record['spans']+[(len(audit_record['text'])+1, len(audit_record['text'])+11),
                                                     (len(audit_record['text'])+12, len(audit_record['text'])+19),
                                                     (len(audit_record['text'])+19, len(audit_record['text'])+20)])
    together, _ = extract_batch(model, tokenizer, [audit_record, audit_other], layers, device, manifest['pooling'])
    padding_error = float(np.max(abs(alone[0]-together[0])))
    causal_error = float(np.max(abs(alone[0]-together[1][:, :len(audit_record['forms'])])))
    # Tokenization at the final word may change if the added suffix alters a BPE
    # boundary; fixed whitespace boundary is used, and this audit must pass.
    tolerance = config.get('audit_atol', 5e-4)
    if not np.allclose(alone[0], together[0], atol=tolerance, rtol=1e-4) or not np.allclose(alone[0], together[1][:, :len(audit_record['forms'])], atol=tolerance, rtol=1e-4):
        raise ValueError(f'extraction audit failed: padding={padding_error}, future={causal_error}')
    manifest.update(status='completed', extraction_seconds=time.perf_counter()-start,
                    audit={'padding_max_abs': padding_error, 'future_max_abs': causal_error, 'atol': tolerance},
                    gpu_name=torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
                    peak_vram_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith('cuda') else 0)
    manifest['words_per_second_including_io'] = sum(len(r['forms']) for r in records)/manifest['extraction_seconds']
    manifest['sentences_per_second_including_io'] = len(records)/manifest['extraction_seconds']
    manifest['energy_joules'] = None
    write_json(output/'tokenization_alignment.json', alignment)
    write_json(output/'manifest.json', manifest)
    seal(output)
    return output
