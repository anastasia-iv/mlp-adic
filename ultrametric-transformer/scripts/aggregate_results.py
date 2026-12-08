from _common import print_json
import argparse
from ultraopt.analysis.aggregate import aggregate


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", default="runs")
    cli.add_argument("--output", default="reports/results/aggregate.json")
    cli.add_argument("--plots", action="store_true")
    args = cli.parse_args()
    result = aggregate(args.runs, args.output)
    if args.plots:
        from ultraopt.analysis.plots import plots
        plots(args.runs)
    print_json({"groups": len(result["summaries"]), "pilot_searches": len(result["pilot_searches"]), "output": args.output})


if __name__ == "__main__":
    main()
