import torch


class BandStatistics:
    """Streaming per-example second moment. Never use a batch-mean gradient."""
    def __init__(self, tree, columns):
        if type(columns) is not int or columns < 1:
            raise ValueError("positive column dimension required")
        self.tree, self.columns = tree, columns
        self.energy = torch.zeros(tree.L+1, dtype=torch.float64)
        self.N = 0

    def update(self, gradient):
        g = gradient.detach().to(device="cpu", dtype=torch.float64)
        if g.shape != (self.tree.m, self.columns) or not bool(torch.isfinite(g).all()):
            raise ValueError("invalid per-example gradient")
        self.energy += torch.tensor([float(d.square().sum()) for d in self.tree.details(g)], dtype=torch.float64)
        self.N += 1

    def coefficients(self):
        if not self.N:
            raise ValueError("no independent calibration examples")
        return self.energy/(self.N*self.columns*torch.tensor(self.tree.ranks, dtype=torch.float64))
