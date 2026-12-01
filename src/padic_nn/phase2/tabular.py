"""Gated real-data experiment: validation-only codebook selection."""

from collections import defaultdict
import itertools
import json
from pathlib import Path
import time

import torch

from padic_nn.arithmetic import ModRing
from padic_nn.data.tabular import iris_data, reverse_digits
from padic_nn.metrics.classification import classification_metrics
from .diagnostics import feasibility, metrics
from .models import Space, forward


def validate_gates(path):
    """Evidence is completed artifact directories, not a self-asserted boolean."""
    if path is None:
        raise ValueError("G5 needs --gate-evidence with completed G1-G4 run directories")
    evidence = json.loads(Path(path).read_text())
    groups = defaultdict(list)
    for stage in ("G1", "G2", "G3", "G4"):
        directories = evidence.get(stage, [])
        if not directories:
            raise ValueError(f"missing {stage} evidence")
        for directory in directories:
            from hashlib import sha256
            directory = Path(directory)
            manifest = json.loads((directory/"manifest.json").read_text())
            checksums = json.loads((directory/"checksums.json").read_text())
            if not {"manifest.json", "results.json"} <= checksums.keys():
                raise ValueError("incomplete gate checksums")
            for name, expected in checksums.items():
                if sha256((directory/name).read_bytes()).hexdigest() != expected:
                    raise ValueError("gate evidence checksum mismatch")
            if manifest["status"] != "completed" or manifest["config"]["stage"] != stage or manifest["config"].get("smoke_only"):
                raise ValueError("gate evidence must be completed non-smoke runs of the named stage")
            if not manifest["environment"]["device"].startswith("cuda"):
                raise ValueError("CPU smoke is not GPU evidence")
            if stage == "G1":
                for row in json.loads((directory/"results.json").read_text()):
                    case = row.get("case", {})
                    if (case.get("p"), case.get("L")) != (2, 4) or row.get("initialization") != "random":
                        continue
                    if row.get("space") != case.get("teacher") or case.get("noise", 0):
                        continue
                    key = (json.dumps(case, sort_keys=True), row.get("optimizer"))
                    groups[key].append(row)
    passing = set()
    for (case, optimizer), rows in groups.items():
        by_seed = {}
        for row in rows:
            if row["seed"] in by_seed:
                raise ValueError("duplicate G1 gate seed: do not select a favorable rerun")
            by_seed[row["seed"]] = row
        if len(by_seed) >= 5 and all(row["metrics_best"]["test"]["ExactAcc"] >= .9 for row in by_seed.values()):
            passing.add(case)
    if len(passing) < 2:
        raise ValueError("G1 gate requires >=2 p=2,L=4 configurations, each >=90% held-out exact at >=5 random-init seeds")


def decode(code, codebook):
    # Fixed external REAL nearest-code decoder. It is not a compatible map
    # and U_k is not a class-accuracy bound for this decoder.
    return min(range(len(codebook)), key=lambda c: (abs(code-codebook[c]), c))


def run_tabular(config, run, device):
    from .controls import fit_control
    from .runner import initialize, train_one
    results = []
    for case in config["cases"]:
        ring, space = ModRing(case["p"], case["L"]), Space(**case["student"])
        for seed in config["seeds"]:
            data, manifest = iris_data(config["dataset_path"], ring, seed+20000)
            for encoding in case.get("encodings", ["canonical", "reverse_digits"]):
                if encoding not in {"canonical", "reverse_digits"}:
                    raise ValueError("unknown feature encoding")
                for method in config["optimizers"]:
                    native_started = time.perf_counter()
                    candidates = []
                    # No test data are passed to training or codebook scoring.
                    for codebook in itertools.permutations(range(3)):
                        if max(codebook) >= ring.modulus:
                            raise ValueError("not enough distinct class codes")
                        pairs = {}
                        for name in ("train", "validation"):
                            pairs[name] = [[[reverse_digits(v, ring) for v in x] if encoding == "reverse_digits" else x,
                                            [codebook[y]]] for x, y in zip(data[name]["quantized"], data[name]["labels"])]
                        diagnostic = {name: feasibility(value, ring) for name, value in pairs.items()}
                        result = train_one(config, space, ring, pairs, initialize(space, ring, seed+30000), method, seed, device)
                        pred = forward(space, torch.tensor([result["best"]], device=device),
                                       torch.tensor([x for x, _ in pairs["validation"]], device=device), ring, config["backend"])[0].cpu().tolist()
                        score = classification_metrics([decode(a[0], codebook) for a in pred], data["validation"]["labels"])
                        candidates.append({"codebook": codebook, "result": result, "validation_classification": score, "diagnostics": diagnostic})
                    selected = max(candidates, key=lambda c: (c["validation_classification"]["accuracy"], c["validation_classification"]["macro_f1"]))
                    codebook, result = selected["codebook"], selected["result"]
                    all_pairs = {name: [[[reverse_digits(v, ring) for v in x] if encoding == "reverse_digits" else x,
                                         [codebook[y]]] for x, y in zip(value["quantized"], value["labels"])] for name, value in data.items()}
                    result["selected_metrics"] = {}
                    classification = {}
                    for name, pairs in all_pairs.items():
                        pred = forward(space, torch.tensor([result["best"]], device=device),
                                       torch.tensor([x for x, _ in pairs], device=device), ring, config["backend"])[0].cpu().tolist()
                        result["selected_metrics"][name] = metrics(pred, pairs, ring)
                        classification[name] = classification_metrics([decode(a[0], codebook) for a in pred], data[name]["labels"])
                    record = {"case": case, "seed": seed, "encoding": encoding, "optimizer": method, "selected_codebook": codebook,
                              "selection": "validation accuracy then macro-F1; lexicographic codebook tie break; test accessed only after selection",
                              "decoder": "fixed Euclidean nearest canonical class code, ties smallest class index",
                              "classification": classification, "selected_result": result, "all_validation_candidates": candidates,
                              "dataset_manifest": manifest, "diagnostics": {name: feasibility(value, ring) for name, value in all_pairs.items()},
                              "encoding_compatibility": "reverse_digits is an explicitly non-1-Lipschitz external control" if encoding == "reverse_digits" else "external quantization, not claimed p-adically compatible",
                              "codebook_search_exact_forwards": sum(c["result"]["exact_forwards"] for c in candidates),
                              "codebook_selection_exact_forwards": len(candidates),
                              "extra_final_report_exact_forwards": len(all_pairs),
                              "codebook_search_seconds_including_reports": time.perf_counter()-native_started}
                    record["total_exact_forwards_including_reports"] = (record["codebook_search_exact_forwards"]+
                        sum(c["result"]["extra_report_exact_forwards"] for c in candidates)+len(candidates)+len(all_pairs))
                    record["controls"] = []
                    for kind in config.get("controls", []):
                        for loss in config.get("control_losses", ["digit_ce", "residue_mse"]):
                            control_started = time.perf_counter()
                            trials, chosen, chosen_predictor = [], None, None
                            for book in itertools.permutations(range(3)):
                                control_pairs = {name: [[x, [book[y]]] for (x, _), y in zip(all_pairs[name], data[name]["labels"])]
                                                 for name in ("train", "validation")}
                                control, predictor = fit_control(control_pairs, ring, seed, space.count(ring.precision),
                                                                 config["budget"]["exact_forwards"], device, kind, loss,
                                                                 config["budget"].get("wall_seconds"), return_predictor=True)
                                classification = classification_metrics([decode(a[0], book) for a in control["decoded_predictions"]["validation"]], data["validation"]["labels"])
                                trial = {"codebook": book, "result": control, "validation_classification": classification}
                                trials.append(trial)
                                score = lambda t: (t["validation_classification"]["accuracy"], t["validation_classification"]["macro_f1"])
                                if chosen is None or score(trial) > score(chosen):
                                    chosen, chosen_predictor = trial, predictor
                            with torch.no_grad():
                                pred, _ = chosen_predictor([x for x, _ in all_pairs["test"]])
                            book = chosen["codebook"]
                            target_pairs = [[x, [book[y]]] for (x, _), y in zip(all_pairs["test"], data["test"]["labels"])]
                            chosen["result"]["metrics"]["test"] = metrics(pred, target_pairs, ring)
                            chosen["result"]["test_classification"] = classification_metrics([decode(a[0], book) for a in pred], data["test"]["labels"])
                            chosen["result"]["extra_report_forwards"] += 1
                            record["controls"].append({"kind": kind, "loss": loss, "selected_codebook": book,
                                                       "all_validation_candidates": trials, "selected_result": chosen["result"],
                                                       "search_training_forwards": sum(t["result"]["training_forwards"] for t in trials),
                                                       "search_report_forwards": sum(t["result"]["extra_report_forwards"] for t in trials),
                                                       "search_seconds_including_reports": time.perf_counter()-control_started})
                    results.append(record)
    return results
