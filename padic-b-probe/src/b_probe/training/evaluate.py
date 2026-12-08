import math
import numpy as np
import torch

from b_probe.math.expected_distance import all_pairs, hard_decode, soft_prefix_loss
from b_probe.math.tree_targets import tree_to_targets, exhaustive_ceiling
from b_probe.stats.metrics import aggregate_rows, hierarchy_metrics, mst, pair_metrics, spearman
from b_probe.data.controls import control_targets, transform_features


def example(record, features, config, normalizer, type_control, device):
    raw = transform_features(features, record, config['representation'], config['seed'], type_control)
    x = torch.tensor(normalizer.transform(raw), device=device)
    tree = tree_to_targets(record['parents'], config['rho'])
    if config['task'] == 'cophenetic':
        target = control_targets(tree['cophenetic'], record, config['labels'], config['seed'], type_control, config['rho'])
        depth = tree['lca_depth'] if config['labels'] == 'gold' else np.where(target > 0, np.log(np.maximum(target, 1e-30))/math.log(config['rho']), config['L'])
    elif config['task'] == 'graph_path':
        target, depth = tree['graph_path'], None
    else:
        target, depth = tree['word_depth'], None
    return x, torch.tensor(target, dtype=x.dtype, device=device), tree, depth


def objective(model, x, target, config):
    if config['task'] == 'graph_depth':
        # Original depth objective: sum abs error divided by sentence length.
        return (model.depths(model(x))-target).abs().mean()
    pairs = all_pairs([len(x)], x.device)
    _, i, j = pairs.unbind(-1)
    gold = target[i, j]
    if config['probe'] in ('padic', 'ordinary_tree'):
        pi = model(x.unsqueeze(0), config['temperature'])
        total, collisions = x.new_zeros(()), x.new_zeros(())
        for chunk in pairs.split(config['pair_chunk']):
            result = soft_prefix_loss(pi, chunk, target[chunk[:,1], chunk[:,2]], config['rho'])
            pair_loss = result['pair_loss'] if config['objective'] == 'expected_mse' else (result['mean']-target[chunk[:,1], chunk[:,2]]).square()
            total = total+pair_loss.sum()/len(pairs)
            # Only distinct gold objects; type-control equivalence classes exempt.
            collisions = collisions+(result['collision']*(target[chunk[:,1], chunk[:,2]] > 0)).sum()/len(pairs)
        entropy = -(pi * pi.clamp_min(1e-30).log()).sum(-1).mean()
        # Positive coefficient MINIMIZES entropy; strong collapse is an ablation.
        return total+config['collision_weight']*collisions+config['entropy_weight']*entropy
    z = model(x)
    predicted = model.distances(z, i, j)
    if config['task'] == 'graph_path':
        # Original H&M L1: full symmetric matrix sum / n² (diagonal zero).
        return 2*(predicted-gold).abs().sum()/len(x)**2
    return (predicted-gold).square().mean()


@torch.no_grad()
def evaluate(model, dataset, config, normalizer, type_control, device):
    model.eval()
    rows, predictions = [], []
    for record, features in dataset:
        x, target, tree, gold_depth = example(record, features, config, normalizer, type_control, device)
        target_np = target.cpu().numpy()
        n = len(x)
        row = {'id': record['id'], 'document': record['document'], 'words': n,
               'max_dependency_depth': int(max(tree['word_depth'])),
               'representable': bool(tree['leafified'].representability(type_control.ring)['representable']),
               'unseen_type_fraction': sum(w.lower() not in type_control.frequency for w in record['forms'])/n}
        row['unseen_lemma_fraction'] = sum(w.lower() not in type_control.lemmas for w in record['lemmas'])/n
        row['mean_log_training_frequency'] = float(np.mean([np.log1p(type_control.frequency.get(w.lower(),0)) for w in record['forms']]))
        capacity = tree['leafified'].representability(type_control.ring)
        row.update(max_branching=capacity['max_branching'], deepest_split=capacity['deepest_split'])
        if config['task'] == 'graph_depth':
            pred = model.depths(model(x)).cpu().numpy()
            row.update(mse=float(np.mean((pred-target_np)**2)), depth_spearman=spearman(pred, target_np),
                       root_correct=float(pred.argmin() == target_np.argmin()))
            predictions.append({'id': record['id'], 'depths': pred.tolist()})
        else:
            pairs = all_pairs([n], device)
            _, i, j = pairs.unbind(-1)
            codes = None
            if config['probe'] in ('padic', 'ordinary_tree'):
                pi = model(x.unsqueeze(0), config['temperature'])
                digits = pi[0].argmax(-1).cpu().numpy()
                codes = hard_decode(pi)[0].cpu().tolist()
                ring = model.ring
                if config['probe'] == 'ordinary_tree':
                    # Decode prefixes directly, independently of integer arithmetic.
                    depths = np.array([[next((k for k in range(ring.L) if digits[a,k] != digits[b,k]), ring.L)
                                        for b in range(n)] for a in range(n)])
                    pred = np.where(depths == ring.L, 0., config['rho']**depths)
                else:
                    depths = np.array([[ring.common_depth(a, b) for b in codes] for a in codes])
                    pred = np.array([[ring.distance(a, b, config['rho']) for b in codes] for a in codes])
                soft_losses = [soft_prefix_loss(pi, chunk, target[chunk[:,1], chunk[:,2]], config['rho'])['pair_loss'].cpu().numpy()
                               for chunk in pairs.split(config['pair_chunk'])]
                row.update(soft_expected_mse=float(np.concatenate(soft_losses).mean()),
                           collision_rate=float(np.mean(depths[np.triu_indices(n,1)] == ring.L)),
                           unique_codes=len(set(codes)), code_bits=ring.L*math.log2(ring.p),
                           digit_entropy=float(-(pi*pi.clamp_min(1e-30).log()).sum(-1).mean()))
            else:
                z = model(x)
                distances = model.distances(z, i, j).cpu().numpy()
                pred = np.zeros((n, n))
                pred[np.triu_indices(n, 1)] = distances
                pred += pred.T
                # Continuous depth surrogate, not a genuine prefix hierarchy.
                depths = np.maximum(0., np.log(np.maximum(pred, 1e-30))/math.log(config['rho']))
            if config['task'] == 'cophenetic':
                row.update(hierarchy_metrics(pred, target_np, depths, gold_depth, config['L'], seed=config['seed'],depth_cap=config['depth_cap']))
                if 'soft_expected_mse' in row:
                    row['hard_minus_expected_mse'] = row['mse']-row['soft_expected_mse']
                    ceiling = exhaustive_ceiling(target_np,type_control.ring,rho=config['rho'])['minimum_mse'] if type_control.ring.q**n <= 4096 else None
                    row['exact_oracle_minimum_mse'] = ceiling
                    row['hard_mse_above_oracle'] = row['mse']-ceiling if ceiling is not None else None
                # Pair strata are nested within sentence, never bootstrap units.
                ii, jj = np.triu_indices(n,1)
                for name, mask in [('near', jj-ii <= 3), ('far', jj-ii >= 8),
                                   ('deep_lca', gold_depth[ii,jj] >= 3)]:
                    row[name+'_mse'] = pair_metrics(pred, target_np, (ii[mask], jj[mask]))['mse']
            else:
                row.update(pair_metrics(pred, target_np))
                valid = [k for k, tag in enumerate(record['upos']) if tag != 'PUNCT']
                edges = mst(pred, valid)
                gold_edges = mst(tree['graph_path'],valid)
                row['uuas'] = len(edges & gold_edges)/len(gold_edges) if gold_edges else None
                row['uuas_correct_edges'],row['uuas_gold_edges'] = len(edges & gold_edges),len(gold_edges)
                word_correlations = [spearman(pred[k],target_np[k]) for k in range(n)]
                row['wordwise_distance_spearman'] = float(np.mean([v for v in word_correlations if v is not None])) if any(v is not None for v in word_correlations) else None
            predictions.append({'id': record['id'], 'codes': codes, 'distance': pred.tolist()})
        rows.append(row)
    aggregate = aggregate_rows(rows)
    if config['task'] == 'graph_path':
        total_edges = sum(r['uuas_gold_edges'] for r in rows)
        aggregate['uuas_micro'] = {'mean':sum(r['uuas_correct_edges'] for r in rows)/total_edges if total_edges else None,
                                   'valid_sentences':len(rows),'skipped_sentences':0}
    return {'aggregate': aggregate, 'sentences': rows, 'predictions': predictions}
