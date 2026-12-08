"""Equal LR-trial budget per condition. Prints plan; NEVER starts training."""
from _common import parser, config, print_json
import shlex


def main():
    args = parser(__doc__).parse_args()
    cfg = config(args)
    conditions = [(kind, 0) for kind in ("identity", "natural_rope", "contiguous_haar_tree", "balanced_gradient_tree", "diagonal", "diagonal_budget", "head_block")]
    conditions += [("random_tree", seed) for seed in cfg.random_tree_seeds]
    commands = []
    for optimizer in ("sgd", "adamw", "ultra_sgd", "ultra_adamw"):
        for tree, tree_seed in conditions if optimizer.startswith("ultra_") else [("identity", 0)]:
            for lr in cfg.pilot_lr_by_optimizer.get(optimizer, cfg.pilot_lr_candidates):
                command = ["python", "scripts/run_experiment.py", "--config", args.config, "--optimizer", optimizer,
                           "--tree", tree, "--tree-seed", str(tree_seed), "--lr", str(lr), "--seed", str(cfg.seed)]
                if optimizer in {"sgd", "ultra_sgd"}:
                    command += ["--weight-decay", "0"]
                commands.append("CUDA_VISIBLE_DEVICES=1 "+shlex.join(command))
    print_json({"commands": commands, "run_count": len(commands), "total_training_loss_tokens": len(commands)*cfg.token_budget,
                "warning": "PLAN ONLY. Review stage2_summary.md and Stage0 before submitting this expensive series; random-tree replicates are not independent training seeds; LR range may need equally budgeted extension for all methods."})


if __name__ == "__main__":
    main()
