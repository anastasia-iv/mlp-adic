import argparse
from _common import load_config
from b_probe.training.train import train


def main():
    parser = argparse.ArgumentParser(description='P3/P4 one probe, one seed/layer; no test evaluation')
    parser.add_argument('--config', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--math-certificate', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    args = parser.parse_args()
    print(train(load_config(args.config), args.cache, args.output, args.math_certificate, args.device,
                args.resume, args.stop_after_epoch))


if __name__ == '__main__':
    main()
