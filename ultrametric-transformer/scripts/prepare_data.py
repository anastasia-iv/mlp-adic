from _common import parser, config, print_json
from ultraopt.data.fineweb import prepare


def main():
    cli = parser("Prepare immutable FineWeb-Edu document-disjoint token cache")
    cli.add_argument("--train-sequences", type=int, default=32768)
    cli.add_argument("--calibration-sequences", type=int, default=64)
    cli.add_argument("--validation-sequences", type=int, default=256)
    cli.add_argument("--test-sequences", type=int, default=256)
    cli.add_argument("--max-documents", type=int, default=100000)
    args = cli.parse_args()
    cfg = config(args)
    quotas = {name: getattr(args, name+"_sequences") for name in ("train", "calibration", "validation", "test")}
    print_json({"directory": cfg.data_dir, "quotas": quotas} if args.dry_run else prepare(cfg, quotas, args.max_documents))


if __name__ == "__main__":
    main()
