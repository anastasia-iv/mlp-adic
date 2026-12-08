from _common import parser, config, print_json, latest_run
from ultraopt.models.loader import dry_plan
from ultraopt.diagnostics.study import study


def main():
    cli = parser("Structural study on identical AdamW checkpoints; calibration A fit/B heldout")
    cli.add_argument("--trajectory", help="existing run directory with checkpoint-{0,100,200}.pt")
    cli.add_argument("--output", default="reports/results/stage2_summary.json")
    args = cli.parse_args()
    cfg = config(args)
    if args.dry_run:
        print_json(dry_plan(cfg))
    elif not args.trajectory:
        cli.error("--trajectory required: first run baseline AdamW with diagnostic config")
    else:
        from pathlib import Path
        import json
        from ultraopt.utils.logging import write_json
        trajectory = latest_run(cfg, diagnostic=True) if args.trajectory == "latest" else args.trajectory
        result = study(cfg, trajectory, args.device)
        source = Path(result["run_dir"])
        write_json(args.output, json.loads((source/"stage2_summary.json").read_text()))
        Path(args.output).with_suffix(".md").write_text((source/"stage2_summary.md").read_text())
        print_json(result)


if __name__ == "__main__":
    main()
