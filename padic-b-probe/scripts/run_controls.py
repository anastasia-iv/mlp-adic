"""Write a preregistered screening/confirmation plan; NEVER launch a GPU sweep."""

import argparse
import math
from pathlib import Path
import shlex
from _common import load_config
from b_probe.artifacts import write_json
from b_probe.training.config import validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layers', type=int, nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    parser.add_argument('--cache', required=True)
    parser.add_argument('--math-certificate', required=True)
    parser.add_argument('--mode', choices=['screen','controls','confirm'], default='screen')
    args = parser.parse_args()
    base = validate_config(load_config(args.base))
    args.output.mkdir(parents=True, exist_ok=False)
    configs = []
    if args.mode == 'screen':
        for p,L in ((2,8),(3,5),(5,4)):
            for rank in (16,32,64):
                configs.append(dict(base,p=p,L=L,rank=rank))
    elif args.mode == 'controls':
        configs = [dict(base,probe=probe) for probe in ('padic','ordinary_tree','euclidean','poincare','mlp')]
        configs += [dict(base,representation=control) for control in ('position','length','random','shuffle','word_identity','frequency')]
        configs += [dict(base,labels=control) for control in ('label_permutation','shape_tree','word_type')]
        configs += [dict(base,probe='hewitt_manning',task=task,primary='mse') for task in ('graph_path','graph_depth')]
    else:
        if len(set(args.seeds)) < 5:
            raise ValueError('confirmation plan requires at least five independent seeds')
        configs = [base]  # externally locked method/hyperparameters only
    commands, plan = [], []
    for config in configs:
        for layer in args.layers:
            for seed in args.seeds:
                config = validate_config(dict(config,layer=layer,seed=seed))
                label = f'{len(plan):04d}_{config["probe"]}_p{config["p"]}_L{config["L"]}_r{config["rank"]}_layer{layer}_seed{seed}'
                cfg_path = args.output/(label+'.json')
                write_json(cfg_path,config)
                command = ['python','scripts/train_probe.py','--config',str(cfg_path),'--cache',args.cache,
                           '--output',str(args.output/'runs'/label),'--math-certificate',args.math_certificate]
                commands.append(shlex.join(command))
                plan.append({'name':label,'config':config,'bits':config['L']*math.log2(config['p']),
                             'command':commands[-1]})
    write_json(args.output/'plan.json',{'mode':args.mode,'runs':plan,'automatically_executed':False,
               'warning':'p,L grid is NOT equal-bit; do not select layers/methods using test results'})
    (args.output/'commands.txt').write_text('\n'.join(commands)+'\n')
    print(f'{len(plan)} planned runs, NONE executed: {args.output}/commands.txt')


if __name__ == '__main__':
    main()
