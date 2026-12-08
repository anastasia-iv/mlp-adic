from _common import parser, config, print_json, latest_run
from ultraopt.models.loader import dry_plan
from ultraopt.train.engine import train


def main():
    cli = parser("A1 true Qwen continued pretraining, no synthetic benchmark substitution")
    cli.add_argument("--resume", help="trusted local checkpoint only")
    cli.add_argument("--stop-after-steps", type=int, help="interrupt safely at absolute optimizer step, save last.pt")
    args = cli.parse_args()
    cfg = config(args)
    if args.resume == "latest" and not args.dry_run:
        args.resume = str(latest_run(cfg)/"last.pt")
    try:
        print_json(dry_plan(cfg) if args.dry_run else train(cfg, args.device, args.resume, args.stop_after_steps))
    except Exception as error:
        from dataclasses import asdict
        from datetime import datetime, timezone
        from ultraopt.utils.logging import write_json
        write_json("reports/results/last_failure.json", {"timestamp": datetime.now(timezone.utc).isoformat(),
                   "config": asdict(cfg), "exception": type(error).__name__, "reason": str(error), "status": "failed; no optimizer substitution"})
        raise


if __name__ == "__main__":
    main()
