"""External real/low-bit controls. They are never labelled native arithmetic."""

import time

import torch
from torch import nn

from .diagnostics import metrics
from .search import sync


class Control(nn.Module):
    def __init__(self, features, width, outputs, kind):
        super().__init__()
        self.kind = kind
        if kind == "real_gru":
            self.core = nn.GRU(features, width, batch_first=True)
            self.head = nn.Linear(width, outputs)
        else:
            self.core = nn.Linear(features, width)
            self.head = nn.Linear(width, outputs)

    def forward(self, x, hidden=None):
        if self.kind == "real_gru":
            h, hidden = self.core(x, hidden)
            return self.head(h), hidden
        if self.kind == "lowbit_ste":
            def quant(w):
                scale = w.detach().abs().max().clamp_min(1e-8)/127
                value = (w/scale).round().clamp(-127, 127)*scale
                return w+(value-w).detach()
            h = nn.functional.linear(x, quant(self.core.weight), self.core.bias).tanh()
            return nn.functional.linear(h, quant(self.head.weight), self.head.bias), None
        return self.head(self.core(x).tanh()), None


def fit_control(splits, ring, seed, target_parameters, steps, device="cpu", kind="real_mlp",
                loss="digit_ce", wall_seconds=None, return_predictor=False):
    if kind not in {"real_mlp", "lowbit_ste", "real_gru"} or loss not in {"digit_ce", "residue_mse"}:
        raise ValueError("unknown control/loss")
    train = splits["train"]
    sequential = kind == "real_gru"
    pairs = train["pairs"] if isinstance(train, dict) else train
    features = len(pairs[0][0])*ring.precision
    outputs = ring.precision*ring.p if loss == "digit_ce" else 1
    def parameter_count(width):
        core = 3*width*(features+width+2) if sequential else width*(features+1)
        return core+outputs*(width+1)
    width = min(range(1, 1025), key=lambda d: abs(parameter_count(d)-target_parameters))
    def encode(rows):
        return torch.tensor([[(v//ring.p**k) % ring.p/(ring.p-1)
                              for v in x for k in range(ring.precision)] for x in rows], device=device)
    def target(rows):
        if loss == "digit_ce":
            return torch.tensor([[(y[0]//ring.p**k) % ring.p for k in range(ring.precision)] for y in rows], device=device)
        return torch.tensor([[y[0]/(ring.modulus-1)] for y in rows], device=device)
    if sequential:
        trajectories = train["trajectories"]
        tx = torch.stack([encode([x for x, _ in row]) for row in trajectories])
        ty = torch.stack([target([y for _, y in row]) for row in trajectories])
    else:
        tx, ty = encode([x for x, _ in pairs]), target([y for _, y in pairs])
    cuda_devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model = Control(features, width, outputs, kind).to(device)
        initial_state = {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        history = []
        sync(device)
        started = time.perf_counter()
        for step in range(steps):
            if wall_seconds is not None and time.perf_counter()-started >= wall_seconds:
                break
            optimizer.zero_grad()
            out, _ = model(tx)
            objective = (nn.functional.cross_entropy(out.reshape(-1, ring.p), ty.reshape(-1))
                         if loss == "digit_ce" else (out-ty).square().mean())
            objective.backward()
            optimizer.step()
            sync(device)
            history.append({"step": step+1, "seconds": time.perf_counter()-started, "real_loss": float(objective.detach())})

        def decode(out):
            if loss == "digit_ce":
                digits = out.reshape(-1, ring.precision, ring.p).argmax(-1).cpu().tolist()
                return [[sum(v*ring.p**k for k, v in enumerate(row))] for row in digits]
            return out.flatten().mul(ring.modulus-1).round().clamp(0, ring.modulus-1).to(torch.int64).cpu().reshape(-1, 1).tolist()

        def predict(rows, hidden=None):
            inp = encode(rows)
            out, h = model(inp[None] if sequential else inp, hidden)
            return decode(out), h

        model.eval()
        reports, decoded_predictions = {}, {}
        with torch.no_grad():
            for name, value in splits.items():
                p = value["pairs"] if isinstance(value, dict) else value
                if sequential:
                    pred = []
                    for trajectory in value["trajectories"]:
                        output, _ = predict([x for x, _ in trajectory])
                        pred.extend(output)
                else:
                    pred, _ = predict([x for x, _ in p])
                reports[name] = metrics(pred, p, ring)
                decoded_predictions[name] = pred
                if isinstance(value, dict):
                    reports[name]["rollout"] = rollout_metrics(value["trajectories"], ring, predict)
        result = {"kind": kind, "native_forward": False, "loss": loss, "parameter_count": parameter_count(width),
                "target_parameters": target_parameters, "width": width, "backward_evaluations": len(history),
                "training_forwards": len(history), "exact_native_forwards": 0,
                "seconds": history[-1]["seconds"] if history else 0, "history": history, "metrics": reports,
                "decoded_predictions": decoded_predictions,
                "initial_state": initial_state,
                "last_state": {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()},
                "checkpoint_selection": "last real-optimizer iterate; not native best-of-search",
                "extra_report_forwards": sum(len(v["trajectories"]) if sequential and isinstance(v, dict) else 1
                                             for v in splits.values()),
                "extra_rollout_forwards": sum(sum(map(len, v["trajectories"])) for v in splits.values() if isinstance(v, dict)),
                "decoder": "independent digit argmax" if loss == "digit_ce" else "clipped round of normalized real residue",
                "lowbit": "symmetric 8-bit per-layer weights; real activations/accumulation" if kind == "lowbit_ste" else None}
        return (result, predict) if return_predictor else result


def rollout_metrics(trajectories, ring, predict):
    started = time.perf_counter()
    first_errors, norms, exact = [], [], 0
    for trajectory in trajectories:
        state, hidden, predictions = trajectory[0][0][0], None, []
        for (_, u), _ in trajectory:
            result, hidden = predict([[state, u]], hidden)
            state = int(result[0][0])
            predictions.append([state])
        errors = [j for j, (a, (_, y)) in enumerate(zip(predictions, trajectory)) if a != y]
        first_errors.append(errors[0]+1 if errors else None)
        exact += not errors
        norms.append(metrics(predictions, trajectory, ring)["max_padic_error"])
    elapsed = time.perf_counter()-started
    steps = sum(map(len, trajectories))
    return {"first_error_time": first_errors, "never_error_sentinel": None,
            "multistep_fully_exact": exact/len(trajectories), "max_t_padic_error": norms,
            "steps": steps, "seconds_including_python_metrics": elapsed, "steps_per_second": steps/elapsed}
