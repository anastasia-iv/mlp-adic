"""Deterministic teachers and explicit split/noise policies."""

import random

from .diagnostics import feasibility


def validate_counts(counts):
    if len(counts) != 3 or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("counts must contain three positive integers: train/validation/test")


def split_overlap(splits, ring):
    """Observed prefix intersection counts; projections can overlap across splits."""
    from itertools import combinations
    return {f"{a}:{b}": [len({tuple(v % ring.p**k for v in x) for x, _ in splits[a]} &
                            {tuple(v % ring.p**k for v in x) for x, _ in splits[b]})
                          for k in range(1, ring.precision+1)]
            for a, b in combinations(splits, 2)}


def unique_inputs(q, width, count, rng):
    if min(q, width) < 1 or count < 0:
        raise ValueError("invalid finite-space dimensions/count")
    total = q**width
    if count > total:
        raise ValueError(f"requested {count} disjoint inputs in a space of size {total}")
    # Rejection would become pathological near full finite coverage.
    if total <= 1000000:
        numbers = rng.sample(range(total), count)
    else:
        numbers, seen = [], set()
        while len(numbers) < count:
            value = rng.randrange(total)
            if value not in seen:
                seen.add(value)
                numbers.append(value)
    result = []
    for value in numbers:
        row = []
        for _ in range(width):
            row.append(value % q)
            value //= q
        result.append(row)
    return result


def teacher_data(space, ring, teacher_seed, data_seed, counts, noise=0.0, stratum="uniform"):
    validate_counts(counts)
    if not 0 <= noise <= 1:
        raise ValueError("noise probability outside [0,1]")
    if stratum not in {"uniform", "sparse"}:
        raise ValueError("teacher stratum must be declared, not selected after fitting")
    rng = random.Random(teacher_seed)
    theta = [rng.randrange(ring.p if space.family == "digit" else ring.modulus)
             if stratum == "uniform" or rng.random() < 0.2 else 0
             for _ in range(space.count(ring.precision))]
    x = unique_inputs(ring.modulus, space.input_width, sum(counts), random.Random(data_seed))
    noise_rng = random.Random(data_seed ^ 0x51A7)
    pairs = []
    for row in x:
        y = space.reference(theta, row, ring)
        noisy = sum(ring.p**k * (((y[0]//ring.p**k) % ring.p + noise_rng.randrange(1, ring.p)) % ring.p
                               if noise_rng.random() < noise else (y[0]//ring.p**k) % ring.p)
                    for k in range(ring.precision))
        pairs.append([row, [noisy]])
    splits, offset = {}, 0
    for name, count in zip(("train", "validation", "test"), counts):
        if count < 1:
            raise ValueError("each split must be nonempty")
        splits[name] = pairs[offset:offset+count]
        offset += count
    manifest = {"teacher": {"space": space.__dict__, "parameters": theta, "seed": teacher_seed,
                            "p": ring.p, "L": ring.precision, "stratum": stratum,
                            "compatibility": "integer polynomial composition" if space.family != "digit"
                            else "output digit k depends only on input digits 0..k",
                            "noise_free_oracle_ExactAcc": 1.0},
                "data_seed": data_seed, "noise": {"probability": noise, "scheme": "independent digit replacement by a different digit"},
                "split_policy": "uniform without replacement across all splits; distinct complete input vectors",
                "finite_space": ring.modulus**space.input_width,
                "cross_split_prefix_intersections": split_overlap(splits, ring),
                "diagnostics": {name: feasibility(pairs, ring) for name, pairs in splits.items()}}
    return splits, manifest


def sequence_data(ring, seed, counts, length, transition="bilinear", disjoint_pairs=False):
    validate_counts(counts)
    if type(length) is not int or length < 1:
        raise ValueError("trajectory length must be a positive integer")
    if transition not in {"bilinear", "nonlinear"}:
        raise ValueError("unknown recurrence")
    starts = unique_inputs(ring.modulus, 1, sum(counts), random.Random(seed))
    rng, splits, offset = random.Random(seed+1), {}, 0
    used, collisions = set(), {}
    for name, count in zip(("train", "validation", "test"), counts):
        trajectories, pairs, local, rejected = [], [], set(), 0
        for start in starts[offset:offset+count]:
            for attempt in range(10000):
                state, trajectory = start[0], []
                for _ in range(length):
                    u = rng.randrange(ring.modulus)
                    target = (state*u+1 + (state*state if transition == "nonlinear" else 0)) % ring.modulus
                    trajectory.append([[state, u], [target]])
                    state = target
                keys = {tuple(x) for x, _ in trajectory}
                if not disjoint_pairs or not keys & used:
                    break
                rejected += 1
            else:
                raise ValueError("cannot construct requested disjoint transition pairs; finite-state space exhausted")
            trajectories.append(trajectory)
            pairs.extend(trajectory)
            local.update(keys)
        collisions[name] = {"cross_split_transition_pairs": len(local & used), "rejected_trajectories": rejected,
                            "within_split_repeated_pairs": len(pairs)-len(local)}
        used.update(local)
        splits[name] = {"pairs": pairs, "trajectories": trajectories, "starts": [x[0] for x in starts[offset:offset+count]]}
        offset += count
    return splits, {"seed": seed, "length": length, "transition": transition,
                    "cross_split_prefix_intersections": split_overlap({n: v["pairs"] for n, v in splits.items()}, ring),
                    "policy": "disjoint starts and full trajectories; states may collide in finite ring",
                    "require_disjoint_transition_pairs": disjoint_pairs, "collisions": collisions,
                    "diagnostics": {name: feasibility(value["pairs"], ring) for name, value in splits.items()}}
