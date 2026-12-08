from copy import deepcopy
from math import isfinite
from b_probe.math.finite_ring import Ring

DEFAULTS = {'probe': 'padic', 'task': 'cophenetic', 'p': 2, 'L': 8, 'rank': 16,
            'layer': 0, 'seed': 0, 'epochs': 20, 'lr': 0.001, 'weight_decay': 0.,
            'temperature': 1., 'entropy_weight': 0., 'collision_weight': 0.,
            'normalization': 'standard', 'representation': 'hidden', 'labels': 'gold',
            'rho': 0.5, 'max_words': 80, 'min_words': 3, 'primary': 'depth_mae',
            'gradient_clip': 5., 'objective': 'expected_mse', 'pair_chunk': 4096, 'depth_cap': 4}


def validate_config(value):
    unknown = set(value)-DEFAULTS.keys()
    if unknown:
        raise ValueError(f'unknown config keys: {sorted(unknown)}')
    config = deepcopy(DEFAULTS)
    config.update(value)
    for key in ('lr','weight_decay','temperature','entropy_weight','collision_weight','rho','gradient_clip'):
        if not isinstance(config[key], (int,float)) or not isfinite(config[key]):
            raise ValueError(f'{key} must be finite')
    Ring(config['p'], config['L'])
    if not isinstance(config['depth_cap'],int) or not 1 <= config['depth_cap'] <= config['L']:
        raise ValueError('primary depth_cap must lie in [1,L]; fix the SAME cap across compared primes')
    if config['probe'] not in ('padic', 'ordinary_tree', 'euclidean', 'poincare', 'mlp', 'hewitt_manning'):
        raise ValueError('unknown probe')
    if config['task'] not in ('cophenetic', 'graph_path', 'graph_depth'):
        raise ValueError('unknown task')
    if (config['probe'] == 'hewitt_manning') != config['task'].startswith('graph'):
        raise ValueError('Hewitt-Manning graph targets and cophenetic tasks must remain separate')
    if config['task'].startswith('graph') and config['labels'] != 'gold':
        raise ValueError('graph-path task currently supports gold labels only')
    if config['primary'] not in ('depth_mae', 'mse') or (config['task'].startswith('graph') and config['primary'] != 'mse'):
        raise ValueError('invalid primary metric for task')
    for key in ('rank', 'epochs', 'max_words', 'min_words', 'pair_chunk'):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not isinstance(config['seed'], int) or config['seed'] < 0 or not isinstance(config['layer'], int) or config['layer'] < 0:
        raise ValueError('invalid seed/layer')
    if config['min_words'] < 2 or config['min_words'] > config['max_words']:
        raise ValueError('need at least two words and valid length range')
    if not 0 < config['rho'] < 1 or config['lr'] <= 0 or config['temperature'] <= 0 or config['gradient_clip'] <= 0:
        raise ValueError('invalid rho/optimizer/temperature')
    if min(config['weight_decay'], config['entropy_weight'], config['collision_weight']) < 0:
        raise ValueError('negative penalty weight')
    if config['representation'] not in ('hidden', 'random', 'shuffle', 'position', 'length', 'word_identity', 'frequency'):
        raise ValueError('unknown representation control')
    if config['labels'] not in ('gold', 'label_permutation', 'shape_tree', 'word_type'):
        raise ValueError('unknown label control')
    if config['objective'] not in ('expected_mse', 'mean_mse_ablation'):
        raise ValueError('STE/Gumbel are not the primary objective and are not implemented')
    if config['objective'] != 'expected_mse' and config['probe'] not in ('padic', 'ordinary_tree'):
        raise ValueError('mean-distance ablation is only defined for categorical codes')
    return config
