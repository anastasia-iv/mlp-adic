import argparse
from _common import load_config
from b_probe.features.qwen_extractor import extract


def main():
    parser = argparse.ArgumentParser(description='P1 frozen Qwen extraction; no probe training')
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--math-certificate', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args()
    print(extract(load_config(args.config), args.output, args.math_certificate, args.device, args.allow_download))


if __name__ == '__main__':
    main()
