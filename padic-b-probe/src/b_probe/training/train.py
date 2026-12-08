import json
import random
import time
import os
import tempfile
import sys
from pathlib import Path
import numpy as np
import torch

from b_probe.artifacts import digest, environment, read_json, require_math, seal, source_hash, verify_checksums, write_json
from b_probe.baselines.models import build_probe
from b_probe.data.controls import TypeControl, transform_features
from b_probe.features.cache import FeatureCache
from b_probe.features.train_only_normalizer import TrainNormalizer
from .config import validate_config
from .evaluate import evaluate, example, objective


def filter_rows(rows, config):
    return [(r, x) for r, x in rows if config['min_words'] <= len(x) <= config['max_words']]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save_epoch_snapshot(output, state, identity, history):
    """Publish complete epoch directories by atomic rename; ignore partial dirs."""
    directory = Path(tempfile.mkdtemp(prefix='.epoch-incomplete-',dir=output/'checkpoints'))
    torch.save(state,directory/'state.pt')
    write_json(directory/'identity.json',identity)
    write_json(directory/'history.json',history)
    seal(directory)
    directory.rename(output/'checkpoints'/f'epoch_{state["epoch"]:05d}')


def load_epoch_snapshot(output, identity, device):
    snapshots = sorted((output/'checkpoints').glob('epoch_[0-9][0-9][0-9][0-9][0-9]'))
    if not snapshots:
        raise ValueError('no complete epoch checkpoint; restart in a fresh output directory')
    directory = snapshots[-1]
    verify_checksums(directory)
    if read_json(directory/'identity.json') != identity:
        raise ValueError('checkpoint identity mismatch')
    return torch.load(directory/'state.pt',map_location=device,weights_only=False),read_json(directory/'history.json')


def train(config, cache_path, output, math_certificate, device='cpu', resume=False, stop_after_epoch=None):
    require_math(math_certificate)
    config = validate_config(config)
    if str(device).startswith('cuda'):
        if not os.environ.get('CUBLAS_WORKSPACE_CONFIG'):
            raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA deterministic training')
    cache = FeatureCache(cache_path)
    output = Path(output)
    if str(device).startswith('cuda'):
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    seed_all(config['seed'])
    torch.use_deterministic_algorithms(True)
    training = filter_rows(cache.load('train', config['layer']), config)
    validation = filter_rows(cache.load('validation', config['layer']), config)
    if not training or not validation:
        raise ValueError('empty training/validation length stratum')
    types = TypeControl([r for r, _ in training], config['p'], config['L'], config['seed'])
    normalizer = TrainNormalizer(config['normalization']).fit(
        (transform_features(x, r, config['representation'], config['seed'], types), 'train') for r, x in training)
    input_dim = len(normalizer.mean)
    model = build_probe(config, input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    identity = {'config': config, 'cache_fingerprint': cache.fingerprint, 'source_hash': source_hash(),
                'torch': torch.__version__, 'device_type': str(device).split(':')[0],
                'device_identity': {'name':torch.cuda.get_device_name(device),
                                    'uuid':str(torch.cuda.get_device_properties(device).uuid),
                                    'cuda_build':torch.version.cuda} if str(device).startswith('cuda') else 'cpu'}
    manifest = {'status': 'running', 'identity': identity, 'environment': environment(),
                'cache': str(Path(cache_path).resolve()), 'parameters': sum(p.numel() for p in model.parameters()),
                'input_dim': input_dim, 'train_ids': [r['id'] for r,_ in training],
                'validation_ids': [r['id'] for r,_ in validation], 'test_used': False,
                'pair_weighting': 'equal sentences, all distinct unordered within-sentence pairs',
                'energy_joules': None, 'energy_note': 'not instrumented; do not infer energy from wall time',
                'normalizer': normalizer.state()}
    epoch, best, best_epoch, elapsed_previous = 0, float('inf'), -1, 0.
    history, best_model = [], None
    if resume:
        old = read_json(output/'manifest.json')
        if old['identity'] != identity or old['status'] not in ('paused','running','failed') or old['test_used']:
            raise ValueError('resume requires identical source/cache/config and an unfinished run')
        state, history = load_epoch_snapshot(output,identity,device)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'])
        epoch, best, best_epoch = state['epoch'], state['best'], state['best_epoch']
        elapsed_previous = state['elapsed']
        best_model = state['best_model']
        torch.save({'model':best_model},output/'checkpoints/best.pt')
        torch.save(state,output/'checkpoints/last.pt')
        write_json(output/'history.json',history)
        write_json(output/'validation.json',state['best_validation'])
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/'checkpoints').mkdir()
        write_json(output/'config.json', config)
        write_json(output/'math_certificate.json',read_json(math_certificate))
        import yaml
        (output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=True))
        write_json(output/'environment.json', manifest['environment'])
        write_json(output/'sample_ids.json', {'train': manifest['train_ids'], 'validation': manifest['validation_ids']})
        write_json(output/'dataset_hashes.json', cache.checksums)
        write_json(output/'model_revision.json', {k: cache.manifest.get(k) for k in ('model', 'revision', 'pretrained', 'layers', 'pooling')})
        alignment = read_json(cache.path/'tokenization_alignment.json') if (cache.path/'tokenization_alignment.json').exists() else {'synthetic':True,'note':'No tokenizer used for synthetic features'}
        write_json(output/'tokenization_alignment.json',alignment)
        (output/'git_commit.txt').write_text(manifest['environment']['git_commit']+'\n')
    write_json(output/'manifest.json', manifest)
    started = time.perf_counter()
    try:
        while epoch < config['epochs']:
            model.train()
            losses = []
            for index in torch.randperm(len(training)).tolist():
                record, features = training[index]
                x, target, _, _ = example(record, features, config, normalizer, types, device)
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, x, target, config)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite training objective')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            epoch += 1
            report = evaluate(model, validation, config, normalizer, types, device)
            score = report['aggregate'][config['primary']]['mean']
            if score is None or not np.isfinite(score):
                raise ValueError('undefined primary validation metric')
            if score < best:
                best, best_epoch = score, epoch
                best_model = {k:v.detach().clone() for k,v in model.state_dict().items()}
                torch.save({'model': model.state_dict()}, output/'checkpoints/best.pt')
                write_json(output/'validation.json', report)
            history.append({'epoch': epoch, 'train_objective': float(np.mean(losses)), 'validation_primary': score})
            print(f'epoch={epoch}/{config["epochs"]} train={history[-1]["train_objective"]:.6g} '
                  f'validation_{config["primary"]}={score:.6g} best={best:.6g}',file=sys.stderr,flush=True)
            state = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state(),
                     'epoch':epoch,'best':best,'best_epoch':best_epoch,'best_model':best_model,
                     'best_validation':read_json(output/'validation.json'),
                     'elapsed':elapsed_previous+time.perf_counter()-started}
            save_epoch_snapshot(output,state,identity,history)
            torch.save(state, output/'checkpoints/last.pt')
            write_json(output/'history.json', history)
            (output/'metrics.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in history))
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                break
        manifest.update(status='completed' if epoch == config['epochs'] else 'paused', epochs_completed=epoch,
                        best_epoch=best_epoch, validation_primary=best,
                        training_seconds=elapsed_previous+time.perf_counter()-started,
                        peak_vram_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith('cuda') else 0)
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output/'manifest.json', manifest)
        seal(output)
    return output


def select_runs(run_paths, output):
    """Validation-only selection; never opens test features or predictions."""
    candidates = []
    reference = None
    for path in run_paths:
        path = Path(path).resolve()
        checksums = verify_checksums(path)
        manifest = read_json(path/'manifest.json')
        if manifest['status'] != 'completed' or manifest['test_used']:
            raise ValueError('selection accepts completed, test-unseen runs only')
        config = manifest['identity']['config']
        key = (manifest['identity']['cache_fingerprint'], tuple(manifest['validation_ids']),
               config['probe'], config['task'], config['primary'], config['depth_cap'], config['labels'], config['representation'], config['rho'], config['seed'])
        if reference is not None and reference != key:
            raise ValueError('do not select across tasks/seeds/control conditions or sample sets')
        reference = key
        candidates.append({'run': str(path), 'validation_primary': manifest['validation_primary'],
                           'manifest_hash': checksums['manifest.json'], 'best_checkpoint_hash': checksums['checkpoints/best.pt']})
    if not candidates:
        raise ValueError('no candidates')
    selected = min(candidates, key=lambda x: (x['validation_primary'], x['run']))
    result = {'selection_rule': 'minimum preregistered primary validation metric; lexicographic run path breaks ties',
              'selected': selected, 'candidates': candidates}
    output = Path(output)
    if output.exists():
        raise FileExistsError('selection is immutable; choose a fresh path')
    write_json(output, result)
    return result


def final_test(selection_path, math_certificate, device='cpu'):
    require_math(math_certificate)
    selection = read_json(selection_path)
    selected = selection['selected']
    output = Path(selected['run'])
    checksums = verify_checksums(output)
    if checksums['manifest.json'] != selected['manifest_hash'] or checksums['checkpoints/best.pt'] != selected['best_checkpoint_hash']:
        raise ValueError('selected run changed')
    manifest = read_json(output/'manifest.json')
    if manifest['test_used'] or (output/'final_test.json').exists():
        raise ValueError('test already consumed')
    if manifest['identity']['source_hash'] != source_hash():
        raise ValueError('source changed since training')
    config = manifest['identity']['config']
    cache = FeatureCache(manifest['cache'])
    if cache.fingerprint != manifest['identity']['cache_fingerprint']:
        raise ValueError('feature cache changed')
    training = filter_rows(cache.load('train', config['layer']), config)
    types = TypeControl([r for r,_ in training], config['p'], config['L'], config['seed'])
    normalizer = TrainNormalizer.from_state(manifest['normalizer'])
    model = build_probe(config, manifest['input_dim']).to(device)
    model.load_state_dict(torch.load(output/'checkpoints/best.pt', map_location=device, weights_only=True)['model'])
    # Consume before computing, so failures/races cannot silently reuse the test.
    with (output/'test_consumed.json').open('x') as f:
        json.dump({'selection': str(Path(selection_path).resolve()), 'selection_hash': digest(selection)}, f)
    manifest['test_used'] = True
    write_json(output/'manifest.json', manifest)
    try:
        report = evaluate(model, filter_rows(cache.load('test', config['layer']), config), config, normalizer, types, device)
        write_json(output/'final_test.json', {'aggregate': report['aggregate'], 'sentences': report['sentences']})
        (output/'predictions.jsonl').write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in report['predictions']))
    finally:
        seal(output)
    return output/'final_test.json'
