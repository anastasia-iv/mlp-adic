import json
import numpy as np
import pytest
import torch

from b_probe.artifacts import read_json, require_math, source_hash, write_json
from b_probe.features.synthetic import make_synthetic_cache
from b_probe.features.cache import FeatureCache
from b_probe.training.train import train, select_runs, final_test


@pytest.fixture
def certificate(tmp_path):
    # Unit-test-local certificate fixture, NOT delivered as a real P0 artifact.
    path = tmp_path/'fixture_certificate.json'
    write_json(path, {'status':'passed','source_hash':source_hash(),'torch':torch.__version__})
    return path


@pytest.fixture
def cache(tmp_path):
    return make_synthetic_cache(tmp_path/'cache', per_split=3)


def test_source_certificate_and_cache_tamper(certificate,cache):
    require_math(certificate)
    value = read_json(certificate)
    value['source_hash'] = 'wrong'
    write_json(certificate,value)
    with pytest.raises(ValueError,match='stale'):
        require_math(certificate)
    records = FeatureCache(cache).manifest['records']
    with (cache/records[0]['file']).open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='checksum'):
        FeatureCache(cache)


def test_checkpoint_resume_bitwise_and_test_isolation(tmp_path, certificate, cache):
    cfg = {'L':4,'rank':4,'epochs':3,'seed':7,'layer':0}
    full, resumed = tmp_path/'full',tmp_path/'resumed'
    train(cfg,cache,full,certificate)
    assert not (full/'final_test.json').exists()
    assert read_json(full/'manifest.json')['test_used'] is False
    train(cfg,cache,resumed,certificate,stop_after_epoch=1)
    assert read_json(resumed/'manifest.json')['status'] == 'paused'
    train(cfg,cache,resumed,certificate,resume=True)
    a = torch.load(full/'checkpoints/last.pt',weights_only=False)
    b = torch.load(resumed/'checkpoints/last.pt',weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    assert read_json(full/'history.json') == read_json(resumed/'history.json')
    select_runs([full],tmp_path/'selection.json')
    result = final_test(tmp_path/'selection.json',certificate)
    assert result.exists()
    assert len(read_json(result)['sentences']) == 3
    with pytest.raises(ValueError):
        final_test(tmp_path/'selection.json',certificate)


@pytest.mark.parametrize('kind,task', [('ordinary_tree','cophenetic'),('euclidean','cophenetic'),
                                     ('poincare','cophenetic'),('mlp','cophenetic'),
                                     ('hewitt_manning','graph_path'),('hewitt_manning','graph_depth')])
def test_each_baseline_training_smoke(tmp_path,certificate,cache,kind,task):
    run = tmp_path/kind
    train({'probe':kind,'task':task,'primary':'mse','L':4,'rank':3,'epochs':1},cache,run,certificate)
    value = read_json(run/'validation.json')
    assert np.isfinite(value['aggregate']['mse']['mean'])
    assert read_json(run/'manifest.json')['status'] == 'completed'


@pytest.mark.parametrize('mode', ['position','random','shuffle','word_identity','frequency','length'])
def test_representation_controls_training(tmp_path,certificate,cache,mode):
    train({'representation':mode,'L':4,'rank':3,'epochs':1},cache,tmp_path/mode,certificate)


@pytest.mark.parametrize('mode', ['label_permutation','shape_tree','word_type'])
def test_label_controls_training(tmp_path,certificate,cache,mode):
    train({'labels':mode,'L':4,'rank':3,'epochs':1},cache,tmp_path/mode,certificate)


def test_resume_identity_and_selection_guards(tmp_path,certificate,cache):
    config = {'epochs':2,'L':4,'rank':2}
    run = tmp_path/'run'
    train(config,cache,run,certificate,stop_after_epoch=1)
    with pytest.raises(ValueError,match='identical'):
        train(dict(config,seed=9),cache,run,certificate,resume=True)
    with pytest.raises(ValueError,match='completed'):
        select_runs([run],tmp_path/'selection.json')
    train(config,cache,run,certificate,resume=True)
    other = tmp_path/'other'
    train(dict(config,probe='euclidean'),cache,other,certificate)
    with pytest.raises(ValueError,match='do not select'):
        select_runs([run,other],tmp_path/'selection.json')


def test_training_does_not_open_test_features(tmp_path,certificate,cache,monkeypatch):
    original = FeatureCache.load
    def guard(self,split,layer):
        assert split not in ('test','calibration')
        return original(self,split,layer)
    monkeypatch.setattr(FeatureCache,'load',guard)
    train({'epochs':1,'L':4},cache,tmp_path/'run',certificate)


def test_crash_recovery_uses_atomic_snapshot(tmp_path,certificate,cache):
    cfg = {'epochs':2,'L':4,'rank':2}
    run = tmp_path/'run'
    train(cfg,cache,run,certificate,stop_after_epoch=1)
    manifest = read_json(run/'manifest.json')
    manifest['status'] = 'running'  # emulate interruption during the next epoch
    write_json(run/'manifest.json',manifest)
    (run/'checkpoints/.epoch-incomplete-junk').mkdir()
    (run/'checkpoints/last.pt').write_bytes(b'incomplete legacy top-level write')
    train(cfg,cache,run,certificate,resume=True)
    assert read_json(run/'manifest.json')['epochs_completed'] == 2


def test_tree_and_padic_trained_equivalence(tmp_path,certificate,cache):
    for kind in ('padic','ordinary_tree'):
        train({'probe':kind,'epochs':2,'L':4,'rank':2},cache,tmp_path/kind,certificate)
    a = read_json(tmp_path/'padic/validation.json')
    b = read_json(tmp_path/'ordinary_tree/validation.json')
    assert a == b
