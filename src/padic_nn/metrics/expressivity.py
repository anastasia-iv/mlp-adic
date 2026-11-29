from itertools import product


def affine_boolean_tables(input_width: int = 2) -> set[tuple[int, ...]]:
    inputs = list(product((0, 1), repeat=input_width))
    return {tuple((sum(w*x for w, x in zip(weights, vector)) + bias) % 2
                  for vector in inputs)
            for weights in product((0, 1), repeat=input_width) for bias in (0, 1)}


def best_truth_table_gap(target, tables) -> int:
    return min(sum(a != b for a, b in zip(target, table)) for table in tables)
