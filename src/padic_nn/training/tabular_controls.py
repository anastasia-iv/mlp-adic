"""Real classification controls for the independently split Iris pilot."""

import time

from padic_nn.metrics.classification import classification_metrics


def fit_real_classifier(splits, ring, kind, seed, budget, target_parameters):
    import torch
    from torch import nn

    if kind not in {"raw", "quantized", "digits", "gated"}:
        raise ValueError("unknown classifier control")
    n_features = len(splits["train"]["raw"][0]) * (ring.precision if kind == "digits" else 1)
    branches = 3 if kind == "gated" else 1
    parameter_count = lambda d: branches*d*(n_features+1) + 3*(d+1)
    width = min(range(1, 65), key=lambda d: abs(parameter_count(d)-target_parameters))

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.u = nn.Linear(n_features, width)
            if kind == "gated":
                self.v, self.c = nn.Linear(n_features, width), nn.Linear(n_features, width)
            self.head = nn.Linear(width, 3)

        def forward(self, x):
            if kind == "gated":
                h = torch.tanh(self.u(x))*torch.tanh(self.v(x))+self.c(x)
            else:
                h = torch.tanh(self.u(x))
            return self.head(h)

    def features(split):
        if kind == "digits":
            rows = [[(value // ring.p**k) % ring.p / (ring.p-1) for value in row
                     for k in range(ring.precision)] for row in split["quantized"]]
        elif kind == "quantized":
            rows = [[value/(ring.modulus-1) for value in row] for row in split["quantized"]]
        else:
            rows = split["raw"]
        return torch.tensor(rows, dtype=torch.float32)

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = Classifier()
            optimizer = torch.optim.Adam(model.parameters(), lr=.03)
            x, y = features(splits["train"]), torch.tensor(splits["train"]["labels"], dtype=torch.long)
            history = []
            started = time.perf_counter()
            for step in range(budget):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                history.append({"full_evaluations": step+1, "real_cross_entropy": float(loss.detach())})
            elapsed = time.perf_counter()-started
            result = {"kind": f"float_{kind}", "parameter_count": sum(x.numel() for x in model.parameters()),
                      "target_parameter_count": target_parameters, "width": width,
                      "full_training_evaluations": budget, "backward_evaluations": budget,
                      "extra_report_evaluations": 3, "training_seconds": elapsed,
                      "native_arithmetic_forward": False, "optimizer": "real_Adam",
                      "loss_type": "real classification cross-entropy", "history": history}
            with torch.no_grad():
                for name, split in splits.items():
                    prediction = model(features(split)).argmax(-1).tolist()
                    result[name] = classification_metrics(prediction, split["labels"])
            return result, model
    finally:
        torch.set_num_threads(old_threads)
