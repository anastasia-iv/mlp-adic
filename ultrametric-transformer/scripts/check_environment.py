from _common import parser, config, print_json
import subprocess
from ultraopt.models.loader import dry_plan
from ultraopt.models.head_layout import verify_rope
from ultraopt.utils.environment import environment


def main():
    args = parser("Metadata/RoPE regression, no pretrained weights downloaded").parse_args()
    cfg = config(args)
    verify_rope()
    report = {"environment": environment("cpu" if args.dry_run else args.device), "plan": dry_plan(cfg)}
    try:
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        report["nvidia_smi_error"] = str(error)
    print_json(report)


if __name__ == "__main__":
    main()
