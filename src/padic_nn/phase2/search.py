"""Budgeted exact candidate search and a narrowly applicable algebraic lift."""

import random
import time
from collections import Counter

import torch

from .models import forward


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def losses(predictions, targets, ring):
    # Same exact forward objective for all native search methods, including
    # STE selection. Real-valued averaging is external to native forward.
    denominator = predictions.shape[1]*ring.precision
    if not 0 < denominator <= 2**53:
        raise ValueError("objective counts must be nonempty and exactly representable in float64")
    # Accumulate mismatches as integers and divide ONCE. Averaging rounded
    # level fractions can invent strict improvements between equal rational
    # losses (e.g. counts [0,0,5] and [0,1,4] at N=90,L=3).
    counts = torch.stack([(predictions.remainder(ring.p**k) != targets.remainder(ring.p**k))
                          .any(-1).sum(-1, dtype=torch.int64)
                          for k in range(1, ring.precision+1)]).sum(0)
    return counts.to(torch.float64)/denominator


def replace_digit(value, p, level, digit):
    return value + (digit - (value//p**level) % p)*p**level


def solve_mod_p(matrix, rhs, p):
    """RREF over the prime field. Free variables set to zero; no inverses mod p^L."""
    if not matrix or len(matrix) != len(rhs):
        raise ValueError("nonempty aligned system required")
    columns = len(matrix[0])
    if any(len(row) != columns for row in matrix):
        raise ValueError("ragged matrix")
    rows = [[v % p for v in row] + [b % p] for row, b in zip(matrix, rhs)]
    pivots, rank = [], 0
    for col in range(columns):
        pivot = next((j for j in range(rank, len(rows)) if rows[j][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col], -1, p)
        rows[rank] = [(v*inv) % p for v in rows[rank]]
        for j in range(len(rows)):
            if j != rank and rows[j][col]:
                factor = rows[j][col]
                rows[j] = [(a-factor*b) % p for a, b in zip(rows[j], rows[rank])]
        pivots.append(col)
        rank += 1
        if rank == len(rows):
            break
    solvable = all(any(row[:columns]) or row[-1] == 0 for row in rows)
    solution = [0]*columns
    if solvable:
        for j, col in enumerate(pivots):
            solution[col] = rows[j][-1]
    return solution if solvable else None, rank


def jacobian_lift(space, theta, prediction, x, target, ring, backend, remaining, batch_size, min_digit=0):
    """F(theta)=y mod p^k, k>=1 -> linear system for next digit.

    For integer polynomials: F(theta+p^k h) = F(theta)+p^k J h
    mod p^(k+1). Finite differences at this step recover J mod p exactly.
    This is an equality solver, not a general minimizer of discrete loss.
    """
    if space.family == "digit":
        return None, 0, {"status": "not_applicable", "reason": "not polynomial in ring parameters"}
    k = 0
    for level in range(1, ring.precision+1):
        if bool(((prediction-target) % ring.p**level == 0).all()):
            k = level
        else:
            break
    info = {"k": k}
    if not 1 <= k < ring.precision:
        return None, 0, {**info, "status": "not_applicable", "reason": "need a nonfinal root modulo p^k with k>=1"}
    if k < min_digit:
        return None, 0, {**info, "status": "not_applicable", "reason": "next correction would change frozen parameter digits"}
    if len(theta)+1 > remaining:
        return None, 0, {**info, "status": "budget_insufficient"}
    columns = []
    base = prediction.to(torch.int64)
    for start in range(0, len(theta), batch_size):
        indices = list(range(start, min(start+batch_size, len(theta))))
        candidates = [theta.copy() for _ in indices]
        for row, j in zip(candidates, indices):
            row[j] = (row[j]+ring.p**k) % ring.modulus
        evaluated = forward(space, torch.tensor(candidates, device=x.device), x, ring, backend)
        derivative = ((evaluated-base).remainder(ring.modulus)//ring.p**k).remainder(ring.p)
        columns.extend(derivative.reshape(len(indices), -1).cpu().tolist())
    rhs = ((target-base).remainder(ring.modulus)//ring.p**k).remainder(ring.p).flatten().cpu().tolist()
    solution, rank = solve_mod_p(list(map(list, zip(*columns))), rhs, ring.p)
    info.update({"rank": rank, "equations": len(rhs), "unknowns": len(theta),
                 "solvable": solution is not None, "status": "solved" if solution is not None else "inconsistent"})
    candidate = None if solution is None else [(v+ring.p**k*h) % ring.modulus for v, h in zip(theta, solution)]
    return candidate, len(theta), info


def train(space, ring, pairs, initial, method="coordinate_digit", seed=0,
          max_evaluations=1024, wall_seconds=None, batch_size=16, backend="safe",
          device="cpu", min_digit=0, beam_width=4, block_size=16, learning_rate=0.1,
          threshold=0.9, validation_pairs=None, validation_every=256):
    if method not in {"coordinate_digit", "block_digit", "population", "jacobian", "ste"}:
        raise ValueError("unknown optimizer")
    if max_evaluations < 1 or batch_size < 1 or not 0 <= min_digit < ring.precision or min(beam_width, block_size) < 1:
        raise ValueError("invalid budget/batch size/frozen precision")
    if not pairs or not 0 < threshold <= 1:
        raise ValueError("nonempty training data and threshold in (0,1] required")
    if wall_seconds is not None and wall_seconds <= 0:
        raise ValueError("wall_seconds must be positive")
    if validation_every < 1:
        raise ValueError("validation cadence must be positive")
    if len(initial) != space.count(ring.precision):
        raise ValueError("wrong initialization length")
    if space.family == "digit" and (method in {"jacobian", "ste"} or min_digit):
        raise ValueError("M3 digit parameters do not use ring-parameter digit lifting/STE")
    rng, q = random.Random(seed), ring.modulus
    x = torch.tensor([a for a, _ in pairs], dtype=torch.int64, device=device)
    y = torch.tensor([b for _, b in pairs], dtype=torch.int64, device=device)
    if validation_pairs:
        vx = torch.tensor([a for a, _ in validation_pairs], dtype=torch.int64, device=device)
        vy = torch.tensor([b for _, b in validation_pairs], dtype=torch.int64, device=device)
    current = [int(t) % q for t in initial]
    if space.family == "digit":
        current = [t % ring.p for t in current]
    blocks = space.blocks(ring.precision)
    levels = [0] if space.family == "digit" else list(range(min_digit, ring.precision))
    archive, history, jacobians, update_levels = [], [], [], Counter()
    accepted, rejected, unchanged, evaluations, cursor, surrogate_forwards = 0, 0, 0, 0, 0, 0
    sync(device)
    started = time.perf_counter()
    prediction = forward(space, torch.tensor([current], device=device), x, ring, backend)
    best_loss = float(losses(prediction, y, ring)[0])
    initial_evaluation_seconds = time.perf_counter()-started
    evaluations += 1
    best, last, last_loss, current_prediction = current.copy(), current.copy(), best_loss, prediction[0]
    archive = [(best_loss, current.copy())]
    first_threshold = None
    validation_count, next_validation = 0, 1
    validation_thresholds = [None]*ring.precision
    validation_history = []
    if method == "ste":
        master = torch.tensor([current], dtype=torch.float64, device=device, requires_grad=True)
        adam = torch.optim.Adam([master], lr=learning_rate)
        ste_prediction = prediction

    def record():
        nonlocal first_threshold, evaluations, validation_count, next_validation
        if validation_pairs and evaluations >= next_validation and evaluations < max_evaluations:
            vp = forward(space, torch.tensor([best], device=device), vx, ring, backend)[0]
            acc = [float((vp.remainder(ring.p**k) == vy.remainder(ring.p**k)).all(-1).to(torch.float64).mean())
                   for k in range(1, ring.precision+1)]
            evaluations += 1  # charged, not hidden outside the training budget
            validation_count += 1
            sync(device)
            monitor = {"exact_forwards": evaluations, "seconds": time.perf_counter()-started, "Acc_k": acc}
            validation_history.append(monitor)
            for k, value in enumerate(acc):
                if validation_thresholds[k] is None and value >= threshold:
                    validation_thresholds[k] = monitor.copy()
            next_validation = evaluations+validation_every
        sync(device)
        elapsed = time.perf_counter()-started
        exact_acc = float((current_prediction == y).all(-1).to(torch.float64).mean())
        if first_threshold is None and exact_acc >= threshold:
            first_threshold = {"exact_forwards": evaluations, "seconds": elapsed, "train_ExactAcc": exact_acc}
        history.append({"exact_forwards": evaluations,
                        "training_candidate_forwards": evaluations-validation_count,
                        "validation_forwards": validation_count,
                        "sample_forwards": (evaluations-validation_count)*len(pairs)+validation_count*len(validation_pairs or []),
                        "seconds": elapsed, "best_loss": best_loss, "last_loss": last_loss,
                        "train_ExactAcc": exact_acc})

    record()
    while evaluations < max_evaluations:
        if wall_seconds is not None and time.perf_counter()-started >= wall_seconds:
            break
        count = min(batch_size, max_evaluations-evaluations)
        proposals = []
        if method == "jacobian":
            candidate, cost, info = jacobian_lift(space, current, current_prediction, x, y, ring,
                                                 backend, max_evaluations-evaluations, batch_size, min_digit)
            evaluations += cost
            jacobians.append({"exact_forwards": evaluations, **info})
            if candidate is not None:
                proposals = [candidate]
            # Inapplicable/inconsistent systems explicitly fall back to search;
            # no claim that lifting solved the optimization problem.
            if evaluations >= max_evaluations:
                record()
                break
        if method == "ste":
            adam.zero_grad()
            relaxed = forward(space, master, x, ring, backend, relaxed=True)
            # Forward objective is exact native prefix mismatch; gradient is
            # a declared real residue-MSE surrogate, not a p-adic derivative.
            surrogate = ((relaxed-y)/q).square().mean()
            surrogate_forwards += 1
            objective = losses(ste_prediction, y, ring).mean().detach() + (surrogate-surrogate.detach())
            objective.backward()
            if not bool(torch.isfinite(master.grad).all()):
                raise FloatingPointError("nonfinite surrogate derivative")
            adam.step()
            with torch.no_grad():
                master.remainder_(q)
                if min_digit:
                    # Project proposal to the prescribed lower-digit coset.
                    high = torch.floor(master/ring.p**min_digit)*ring.p**min_digit
                    master.copy_(high + torch.tensor(initial, device=device).remainder(ring.p**min_digit))
            proposals = [master.detach().round().to(torch.int64).remainder(q)[0].cpu().tolist()]
            if min_digit:
                proposals[0] = [(v-v % ring.p**min_digit + a % ring.p**min_digit) % q
                                for v, a in zip(proposals[0], initial)]
        if not proposals:
            if method in {"coordinate_digit", "jacobian"}:
                # Keep the pilot's sequential coordinate semantics: never batch
                # dependent sequential updates as if they were independent.
                delta = cursor % (ring.p-1)+1
                coordinate = (cursor//(ring.p-1)) % len(current)
                level = levels[(cursor//((ring.p-1)*len(current))) % len(levels)]
                candidate = current.copy()
                digit = ((candidate[coordinate]//ring.p**level) % ring.p+delta) % ring.p
                candidate[coordinate] = replace_digit(candidate[coordinate], ring.p, level, digit)
                proposals = [candidate]
                cursor += 1
            else:
                for _ in range(count):
                    parent = current if method == "block_digit" else rng.choice(archive)[1]
                    candidate = parent.copy()
                    block = rng.choice(blocks)
                    indices = rng.sample(range(block["start"], block["stop"]),
                                         min(block_size if method == "block_digit" else 1,
                                             block["stop"]-block["start"]))
                    level = rng.choice(levels)
                    for j in indices:
                        digit = ((candidate[j]//ring.p**level) % ring.p + rng.randrange(1, ring.p)) % ring.p
                        candidate[j] = replace_digit(candidate[j], ring.p, level, digit)
                    proposals.append(candidate)
        evaluated = forward(space, torch.tensor(proposals, device=device), x, ring, backend)
        if method == "ste":
            ste_prediction = evaluated
        values = losses(evaluated, y, ring).cpu().tolist()
        evaluations += len(proposals)
        last, last_loss = proposals[-1].copy(), values[-1]
        for j, (candidate, value) in enumerate(zip(proposals, values)):
            if candidate == current:
                unchanged += 1
                continue
            if value <= best_loss:
                for a, b in zip(candidate, current):
                    diff = (a-b) % q
                    if diff:
                        v = 0
                        while diff % ring.p == 0:
                            v += 1
                            diff //= ring.p
                        update_levels[v] += 1
                current, current_prediction = candidate.copy(), evaluated[j]
                accepted += 1
                if value < best_loss:
                    best, best_loss = candidate.copy(), value
            else:
                rejected += 1
            archive.append((value, candidate.copy()))
        archive = sorted({tuple(t): (v, t) for v, t in archive}.values(), key=lambda a: a[0])[:beam_width]
        record()
    return {"best": best, "current": current, "last": last, "best_loss": best_loss, "last_loss": last_loss,
            "history": history, "exact_forwards": evaluations,
            "training_candidate_forwards": evaluations-validation_count, "validation_forwards": validation_count,
            "sample_forwards": history[-1]["sample_forwards"],
            "attempted_changes": evaluations-validation_count-1-sum(v.get("unknowns", 0) for v in jacobians),
            "accepted_steps": accepted, "failed_changes": rejected, "unchanged_proposals": unchanged,
            "update_valuation_counts": dict(update_levels),
            "jacobian": jacobians, "seconds": time.perf_counter()-started,
            "surrogate_forwards": surrogate_forwards, "threshold_train": first_threshold,
            "validation_history": validation_history, "threshold_validation_Acc_k": validation_thresholds,
            "threshold": threshold,
            "initial_evaluation_seconds_including_compile": initial_evaluation_seconds,
            "stop_reason": "evaluation_cap" if evaluations >= max_evaluations else "wall_budget",
            "objective": "mean_k Mismatch_k", "surrogate": "real modular-polynomial residue MSE" if method == "ste" else None,
            "wall_stop_policy": "checked between candidate batches; one batch/RREF may overshoot"}
