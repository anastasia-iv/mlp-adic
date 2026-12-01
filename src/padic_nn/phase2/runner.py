"""Small, explicit staged jobs. No training/driver queries on --dry-run."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from padic_nn.arithmetic import ModRing
from . import BASELINE
from .artifacts import Run, dump, validate_certificate
from .data import teacher_data, sequence_data, split_overlap
from .diagnostics import failure_label, feasibility, metrics
from .models import Space, forward
from .search import train


def project(pairs, q):
    return [[[v % q for v in x], [v % q for v in y]] for x, y in pairs]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def paired_id(case, seed):
    return f"{digest(case)[:12]}-seed{seed}"


def evaluate(space, theta, splits, ring, backend, device):
    import torch
    result = {}
    for name, pairs in splits.items():
        prediction = forward(space, torch.tensor([theta], device=device),
                             torch.tensor([x for x, _ in pairs], device=device), ring, backend)[0].cpu().tolist()
        result[name] = metrics(prediction, pairs, ring)
    return result


def initialize(space, ring, seed):
    rng = random.Random(seed)
    return [rng.randrange(ring.p if space.family == "digit" else ring.modulus) for _ in range(space.count(ring.precision))]


def train_one(config, space, ring, splits, initial, method, seed, device, **options):
    import torch
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    options = {**config.get("optimizer_options", {}).get(method, {}), **options}
    result = train(space, ring, splits["train"], initial, method, seed,
                   max_evaluations=options.pop("max_evaluations", config["budget"]["exact_forwards"]),
                   wall_seconds=options.pop("wall_seconds", config["budget"].get("wall_seconds")),
                   batch_size=config["budget"]["candidate_batch"], backend=config["backend"], device=device,
                   validation_pairs=splits["validation"], validation_every=config["budget"].get("validation_every", 256),
                   **options)
    result["metrics_best"] = evaluate(space, result["best"], splits, ring, config["backend"], device)
    result["metrics_last"] = evaluate(space, result["last"], splits, ring, config["backend"], device)
    result["extra_report_exact_forwards"] = 2*len(splits)
    result["extra_report_sample_forwards"] = 2*sum(map(len, splits.values()))
    result["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device) if cuda else None
    result["initial"] = initial
    result["space"] = asdict(space)
    result["optimizer"] = method
    result["seed"] = seed
    result["budget_protocol"] = {"exact_forwards_cap": config["budget"]["exact_forwards"],
                                  "wall_seconds": config["budget"].get("wall_seconds"),
                                  "validation_every": config["budget"].get("validation_every", 256)}
    return result


def run_teacher(config, run, device):
    from .controls import fit_control
    results = []
    for case_id, case in enumerate(config["cases"]):
        ring = ModRing(case["p"], case["L"])
        teacher = Space(**case["teacher"])
        for seed in config["seeds"]:
            # Shared teacher/data/initialization seeds across optimizers and
            # declared variants; no regeneration on optimizer success/failure.
            teacher_seed, data_seed = seed+10000, seed+20000
            splits, manifest = teacher_data(teacher, ring, teacher_seed, data_seed, config["counts"],
                                            case.get("noise", 0), case.get("stratum", "uniform"))
            pair_id = paired_id(case, seed)
            dump(run.path/"data"/(pair_id+".json"), {"manifest": manifest, "splits": splits})
            students = case.get("students", [case["teacher"]])
            for student_config in students:
                student = Space(**student_config)
                initial = initialize(student, ring, seed+30000)
                for init_mode in config.get("initializations", ["random"]):
                    theta = initial.copy()
                    if init_mode == "near_teacher":
                        if student != teacher:
                            continue
                        theta = manifest["teacher"]["parameters"].copy()
                        rng = random.Random(seed+30000)
                        # Perturb 5% of parameters at one high output digit.
                        for j in rng.sample(range(len(theta)), max(1, len(theta)//20)):
                            theta[j] = (theta[j]+(ring.p**(ring.precision-1) if student.family != "digit" else 1)) % (ring.modulus if student.family != "digit" else ring.p)
                    elif init_mode != "random":
                        raise ValueError("unknown initialization")
                    for method in config["optimizers"]:
                        if student.family == "digit" and method in {"ste", "jacobian"}:
                            continue  # explicitly not applicable, never relabelled as executed
                        result = train_one(config, student, ring, splits, theta, method, seed, device)
                        result.update(pair_id=pair_id, case=case, initialization=init_mode,
                                      diagnostic=manifest["diagnostics"], teacher_oracle="constructive, not an optimizer result",
                                      pairing={"dataset_sha256": digest(splits), "teacher_sha256": digest(manifest["teacher"]),
                                               "initial_sha256": digest(theta), "teacher_seed": teacher_seed, "data_seed": data_seed})
                        if result["metrics_best"]["test"]["ExactAcc"] < 1:
                            result["failure_mechanism"] = failure_label(manifest["diagnostics"]["test"], student == teacher and not case.get("noise", 0))
                        dump(run.path/"raw"/f"{pair_id}-{student.family}-{student.width}-{student.depth}-{init_mode}-{method}.json", result)
                        results.append(result)
                for kind in config.get("controls", []):
                    for loss in config.get("control_losses", ["digit_ce", "residue_mse"]):
                        control = fit_control(splits, ring, seed, student.count(ring.precision),
                                              config["budget"]["exact_forwards"], device, kind, loss,
                                              config["budget"].get("wall_seconds"))
                        control.update(pair_id=pair_id, case=case, reference_space=asdict(student))
                        dump(run.path/"raw"/f"{pair_id}-{student.family}-{student.width}-{student.depth}-{kind}-{loss}.json", control)
                        results.append(control)
    return results


def run_transfer(config, run, device):
    results = []
    for case_id, case in enumerate(config["cases"]):
        levels = case["levels"]
        if levels != sorted(set(levels)) or levels[0] < 1:
            raise ValueError("precision stages must strictly increase")
        ring, space = ModRing(case["p"], levels[-1]), Space(**case["teacher"])
        if space.family == "digit":
            raise ValueError("G3 ring-parameter digit transfer is specified for polynomial M2, not M3 coefficients")
        for seed in config["seeds"]:
            splits, manifest = teacher_data(space, ring, seed+10000, seed+20000, config["counts"])
            pair_id = paired_id(case, seed)
            dump(run.path/"data"/(pair_id+".json"), {"manifest": manifest, "splits": splits})
            initial = initialize(space, ring, seed+30000)
            total = config["budget"]["exact_forwards"]
            if total < len(levels):
                raise ValueError("budget too small for precision schedule")
            for variant in config["variants"]:
                if variant not in {"scratch", "freeze_zero", "freeze_random", "reopt_random", "independent"}:
                    raise ValueError("unknown transfer variant")
                schedule = [levels[-1]] if variant == "scratch" else levels
                budgets = [total//len(schedule)]*len(schedule)
                budgets[-1] += total-sum(budgets)
                stage_results, previous, prev_level = [], None, 0
                for k, budget in zip(schedule, budgets):
                    stage_ring = ModRing(ring.p, k)
                    stage_splits = {name: project(pairs, stage_ring.modulus) for name, pairs in splits.items()}
                    rng = random.Random(seed+40000+k)
                    theta = [v % stage_ring.modulus for v in initial]
                    if previous is not None and variant != "independent":
                        theta = [v + (rng.randrange(ring.p**(k-prev_level))*ring.p**prev_level if variant != "freeze_zero" else 0)
                                 for v in previous]
                    min_digit = prev_level if previous is not None and variant.startswith("freeze") else 0
                    wall = config["budget"].get("wall_seconds")
                    if wall is not None:
                        wall /= len(schedule)
                    stage = train_one(config, space, stage_ring, stage_splits, theta,
                                      config["optimizers"][0], seed, device, max_evaluations=budget,
                                      wall_seconds=wall, min_digit=min_digit)
                    stage["L"] = k
                    stage["diagnostics"] = {name: feasibility(pairs, stage_ring) for name, pairs in stage_splits.items()}
                    stage["cross_split_prefix_intersections"] = split_overlap(stage_splits, stage_ring)
                    if previous is not None and variant != "independent":
                        stage["initial_parameter_prefix_preserved"] = all(a % ring.p**prev_level == b for a, b in zip(theta, previous))
                        stage["trained_parameter_prefix_preserved"] = all(a % ring.p**prev_level == b for a, b in zip(stage["best"], previous))
                    stage_results.append(stage)
                    previous, prev_level = stage["best"], k
                result = {"pair_id": pair_id, "case": case, "seed": seed, "variant": variant, "stages": stage_results,
                          "pairing": {"dataset_sha256": digest(splits), "teacher_sha256": digest(manifest["teacher"]),
                                      "initial_sha256": digest(initial)},
                          "total_exact_forwards": sum(s["exact_forwards"] for s in stage_results),
                          "total_seconds": sum(s["seconds"] for s in stage_results),
                          "final_metrics": stage_results[-1]["metrics_best"],
                          "prefix_preservation_is_success": False}
                crossing = stage_results[-1]["threshold_validation_Acc_k"][-1]
                result["cost_to_final_validation_threshold"] = None if crossing is None else {
                    "exact_forwards": sum(s["exact_forwards"] for s in stage_results[:-1])+crossing["exact_forwards"],
                    "seconds": sum(s["seconds"] for s in stage_results[:-1])+crossing["seconds"],
                    "threshold": stage_results[-1]["threshold"], "censored_if_null": True}
                dump(run.path/"raw"/f"{pair_id}-{variant}.json", result)
                results.append(result)
    return results


def run_sequence(config, run, device):
    import torch
    from .controls import fit_control, rollout_metrics
    results = []
    for case_id, case in enumerate(config["cases"]):
        ring = ModRing(case["p"], case["L"])
        for seed in config["seeds"]:
            splits, manifest = sequence_data(ring, seed+20000, config["counts"], case["length"],
                                             case.get("transition", "bilinear"), case.get("disjoint_pairs", False))
            pairs = {name: value["pairs"] for name, value in splits.items()}
            pair_id = paired_id(case, seed)
            dump(run.path/"data"/(pair_id+".json"), {"manifest": manifest, "splits": splits})
            for student_config in case["students"]:
                space = Space(**student_config)
                for method in config["optimizers"]:
                    result = train_one(config, space, ring, pairs, initialize(space, ring, seed+30000), method, seed, device)
                    theta = torch.tensor([result["best"]], device=device)
                    def predict(rows, hidden=None):
                        return forward(space, theta, torch.tensor(rows, device=device), ring, config["backend"])[0].cpu().tolist(), None
                    result["rollout"] = {name: rollout_metrics(value["trajectories"], ring, predict) for name, value in splits.items()}
                    result["extra_rollout_exact_forwards"] = sum(len(t) for v in splits.values() for t in v["trajectories"])
                    result.update(pair_id=pair_id, case=case, data_manifest=manifest)
                    dump(run.path/"raw"/f"{pair_id}-{space.family}-{space.width}-{space.depth}-{method}.json", result)
                    results.append(result)
            for kind in config.get("controls", []):
                reference = next((s for s in case["students"] if s["family"] == "gated"), case["students"][0])
                control = fit_control(splits, ring, seed, Space(**reference).count(ring.precision),
                                      config["budget"]["exact_forwards"], device, kind,
                                      wall_seconds=config["budget"].get("wall_seconds"))
                control.update(pair_id=pair_id, case=case, reference_space=reference)
                dump(run.path/"raw"/f"{pair_id}-{kind}.json", control)
                results.append(control)
            def algebraic(rows, hidden=None):
                return [[(s*u+1+(s*s if case.get("transition") == "nonlinear" else 0)) % ring.modulus] for s, u in rows], None
            baseline = {name: {"one_step": metrics(algebraic([x for x, _ in value["pairs"]])[0], value["pairs"], ring),
                               "rollout": rollout_metrics(value["trajectories"], ring, algebraic)} for name, value in splits.items()}
            results.append({"pair_id": pair_id, "case": case, "kind": "deterministic_algebraic", "metrics": baseline})
    return results


def validate_config(config):
    from .backend import bounds
    from .data import validate_counts
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    if config.get("baseline_sha") != BASELINE:
        raise ValueError("baseline SHA must name the immutable pilot")
    if config["stage"] not in {"G0", "G1", "G2", "G3", "G4", "G5"}:
        raise ValueError("unknown stage")
    if config["stage"] != "G0" and len(set(config["seeds"])) < 5 and not config.get("smoke_only", False):
        raise ValueError("confirmatory runs require >=5 distinct seeds")
    if config["stage"] == "G0":
        if not config.get("backends") or any(b not in {"safe", "triton"} for b in config["backends"]):
            raise ValueError("G0 needs explicit safe/triton backends")
        return
    if len(set(config["seeds"])) != len(config["seeds"]) or any(type(s) is not int for s in config["seeds"]):
        raise ValueError("seed list must consist of distinct integers")
    budget = config["budget"]
    if any(type(budget[k]) is not int or budget[k] < 1 for k in ("exact_forwards", "candidate_batch")):
        raise ValueError("positive integer budgets required")
    if budget.get("wall_seconds") is not None and budget["wall_seconds"] <= 0:
        raise ValueError("wall_seconds must be positive")
    allowed = {"coordinate_digit", "block_digit", "population", "jacobian", "ste"}
    if not config.get("optimizers") or not set(config["optimizers"]) <= allowed:
        raise ValueError("unknown/empty optimizer list")
    if len(set(config["optimizers"])) != len(config["optimizers"]):
        raise ValueError("duplicate optimizers would overwrite raw run files")
    if not config.get("cases"):
        raise ValueError("explicit cases required")
    if len({digest(case) for case in config["cases"]}) != len(config["cases"]):
        raise ValueError("duplicate cases would pseudoreplicate identical teacher/data seeds")
    if config["stage"] != "G5":
        validate_counts(config["counts"])
    for case in config["cases"]:
        levels = case.get("levels", [case.get("L")])
        if any(type(k) is not int or k < 1 for k in levels) or levels != sorted(set(levels)):
            raise ValueError("positive, strictly increasing precision levels required")
        for level in levels:
            ring = ModRing(case["p"], level)
            bounds(ring.modulus, 1, config["backend"])
        if config["stage"] in {"G1", "G2", "G3"}:
            teacher = Space(**case["teacher"])
            if sum(config["counts"]) > ring.modulus**teacher.input_width:
                raise ValueError("more disjoint samples than complete input vectors")
            for student in case.get("students", [case["teacher"]]):
                if Space(**student).input_width != teacher.input_width:
                    raise ValueError("teacher and student input widths differ")
        if config["stage"] == "G3":
            if teacher.family == "digit" or len(config["optimizers"]) != 1:
                raise ValueError("G3 requires one polynomial-parameter optimizer/architecture")
            if budget["exact_forwards"] < len(levels):
                raise ValueError("not enough forwards for all precision stages")
        if config["stage"] == "G4":
            if case["length"] < 1 or sum(config["counts"]) > ring.modulus:
                raise ValueError("invalid length or insufficient distinct starts")
            if any(Space(**s).input_width != 2 for s in case["students"]):
                raise ValueError("sequence transition inputs must be (state, control)")
        if config["stage"] == "G5" and (Space(**case["student"]).input_width != 4 or ring.modulus < 3):
            raise ValueError("Iris requires four input features and three distinct class codes")
    if config["stage"] == "G2":
        for case in config["cases"]:
            if case["teacher"]["family"] != "gated" or case.get("students", [case["teacher"]]) != [case["teacher"]]:
                raise ValueError("G2 fixes identical M2 architecture; change only optimizer")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="results/stage2")
    parser.add_argument("--certificate", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="G0 only: explicit opt-in to performance grid")
    parser.add_argument("--gate-evidence", type=Path, help="G5 requires preregistered G1-G4 pass evidence")
    args = parser.parse_args(argv)
    import yaml
    config = yaml.safe_load(args.config.read_text())
    validate_config(config)
    if args.benchmark and config["stage"] != "G0":
        raise ValueError("--benchmark is only valid for G0")
    if args.dry_run:
        print(json.dumps({"baseline": BASELINE, "config": config, "device": args.device,
                          "gpu_initialized": False, "benchmark_requested": args.benchmark}, indent=2))
        return
    if args.cpu_smoke:
        if not config.get("smoke_only") or args.device != "cpu":
            raise ValueError("--cpu-smoke requires smoke_only: true and --device cpu")
    elif not args.device.startswith("cuda"):
        raise ValueError("CPU work requires explicit smoke config/flag; GPU results must be CUDA")
    if config["stage"] != "G0" and not args.cpu_smoke:
        if args.certificate is None:
            raise ValueError("G0 certificate required before native GPU training")
        for case in config["cases"]:
            for k in case.get("levels", [case.get("L")]):
                validate_certificate(args.certificate, case["p"]**k, config["backend"], args.device)
    if not args.cpu_smoke:
        import torch
        torch.cuda.set_device(args.device)
    run = Run(args.output, config, args.device)
    try:
        if args.certificate:
            dump(run.path/"g0_evidence.json", json.loads(args.certificate.read_text()))
        if config["stage"] == "G0":
            from .g0 import certify, benchmark
            certificate = certify(args.device, config["backends"])
            dump(run.path/"certificate.json", certificate)
            result = {"certificate": certificate, "benchmarks": benchmark(config, args.device) if args.benchmark else []}
        elif config["stage"] in {"G1", "G2"}:
            result = run_teacher(config, run, args.device)
        elif config["stage"] == "G3":
            result = run_transfer(config, run, args.device)
        elif config["stage"] == "G4":
            result = run_sequence(config, run, args.device)
        else:
            from .tabular import run_tabular, validate_gates
            validate_gates(args.gate_evidence)
            result = run_tabular(config, run, args.device)
        run.finish(result)
        print(run.path)
    except BaseException as error:
        run.fail(error)
        raise


if __name__ == "__main__":
    main()
