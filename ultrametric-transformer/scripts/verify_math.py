from _common import print_json
import argparse
import torch
import yaml
from ultraopt.math.tree_projectors import TreeProjectors
from ultraopt.math.band_statistics import BandStatistics
from ultraopt.math.preconditioner import normalized_gains
from ultraopt.utils.logging import write_json, fingerprint


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", default="configs/math_toy.yaml")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--output", default="reports/results/math_checks.json")
    args = cli.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])
    rows = []
    for m, p in cfg["blocks"]:
        tree = TreeProjectors(torch.randperm(m), p)
        D = tree.explicit()
        assert torch.allclose(sum(D), torch.eye(m, dtype=torch.float64), atol=1e-12)
        for i, d in enumerate(D):
            assert torch.allclose(d@d, d, atol=1e-12) and torch.allclose(d, d.T, atol=1e-12)
            for j in range(i):
                assert (d@D[j]).norm() < 1e-12
        stats = BandStatistics(tree, 5)
        G = torch.randn(4, m, 5, dtype=torch.float64)
        for grad in G:
            stats.update(grad)
        C = sum(g@g.T for g in G)/20
        exact = torch.stack([(d*C).sum()/r for d, r in zip(D, tree.ranks)])
        assert torch.allclose(stats.coefficients(), exact, atol=1e-12)
        gains, _ = normalized_gains(exact, tree.ranks)
        assert torch.linalg.eigvalsh(sum(a*d for a, d in zip(gains, D))).min() > 0
        x = G[0].to(args.device)
        assert torch.allclose(tree.apply(x, gains).cpu(), tree.apply(G[0], gains), atol=1e-10)
        rows.append({"m": m, "p": p, "ranks": tree.ranks, "lambda_max_error": float((stats.coefficients()-exact).abs().max())})
    result = {"status": "passed", "device": args.device, "source_sha": fingerprint(), "checks": rows}
    write_json(args.output, result)
    print_json(result)


if __name__ == "__main__":
    main()
