"""Ordinary real baselines with an explicit digit-classification decoder."""

from __future__ import annotations

import time

from padic_nn.metrics import native_metrics


def fit_float_control(data, ring, kind, seed, budget, target_parameters):
    import torch
    from torch import nn

    if kind not in {"float_raw", "float_digits", "float_gated"}:
        raise ValueError("unknown real control")
    n_inputs = len(data["train"][0][0])
    n_features = n_inputs * ring.precision if kind == "float_digits" else n_inputs
    n_logits = ring.p * ring.precision

    def make_model(width):
        if kind != "float_gated":
            return nn.Sequential(nn.Linear(n_features, width), nn.Tanh(), nn.Linear(width, n_logits))

        class FloatGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.u, self.v, self.c = (nn.Linear(n_features, width) for _ in range(3))
                self.head = nn.Linear(width, n_logits)

            def forward(self, x):
                return self.head(torch.tanh(self.u(x)) * torch.tanh(self.v(x)) + self.c(x))

        return FloatGate()

    def count(width):
        branches = 3 if kind == "float_gated" else 1
        return branches * width * (n_features + 1) + n_logits * (width + 1)

    width = min(range(1, 65), key=lambda d: abs(count(d) - target_parameters))

    def features(pairs):
        if kind == "float_digits":
            return torch.tensor([[(value // ring.p**k) % ring.p / (ring.p-1)
                                  for value in x for k in range(ring.precision)] for x, _ in pairs])
        return torch.tensor([[value / (ring.modulus-1) for value in x] for x, _ in pairs])

    def targets(pairs):
        return torch.tensor([[(y[0] // ring.p**k) % ring.p for k in range(ring.precision)]
                             for _, y in pairs], dtype=torch.long)

    # Avoid changing a caller's global RNG or thread count.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = make_model(width)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
            train_x, train_y = features(data["train"]), targets(data["train"])
            history = []
            started = time.perf_counter()
            for step in range(budget):
                optimizer.zero_grad()
                logits = model(train_x).reshape(-1, ring.precision, ring.p)
                loss = nn.functional.cross_entropy(logits.reshape(-1, ring.p), train_y.reshape(-1))
                loss.backward()
                optimizer.step()
                history.append({"full_evaluations": step+1, "real_cross_entropy": float(loss.detach())})
            elapsed = time.perf_counter() - started
            metrics = {}
            model.eval()
            with torch.no_grad():
                for split in ("train", "validation", "test"):
                    digits = model(features(data[split])).reshape(-1, ring.precision, ring.p).argmax(-1)
                    predictions = [[sum(int(digit) * ring.p**k for k, digit in enumerate(row))]
                                   for row in digits.tolist()]
                    metrics[split] = native_metrics(predictions, [y for _, y in data[split]], ring)
            return {"kind": kind, "parameter_count": sum(x.numel() for x in model.parameters()),
                    "target_native_parameter_count": target_parameters,
                    "matching_policy": "closest count with integer hidden width 1..64; report actual count",
                    "hidden_width": width, "full_training_evaluations": budget,
                    "backward_evaluations": budget, "extra_report_evaluations": 3,
                    "training_seconds": elapsed, "history": history,
                    "native_arithmetic_forward": False, "dtype": "torch.float32",
                    "optimizer": "real_Adam", "loss_type": "real digit cross-entropy", **metrics}, model
    finally:
        torch.set_num_threads(previous_threads)
