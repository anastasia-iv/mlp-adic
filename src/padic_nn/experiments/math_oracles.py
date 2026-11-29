"""Exhaustive tiny expressivity oracles; no training is needed for the proof."""

from __future__ import annotations

import argparse
from itertools import product
import json

from padic_nn.arithmetic import ModRing
from padic_nn.arithmetic.sage_bridge import verify_sage
from padic_nn.data.synthetic import boolean_data
from padic_nn.metrics.expressivity import affine_boolean_tables, best_truth_table_gap
from padic_nn.models.gated_resnet import boolean_gate_network
from padic_nn.models.parameterized import ModelSpace
from padic_nn.functions.digitwise import DigitwiseTFunction
from padic_nn.training import ExactBruteForce, Trainer
from padic_nn.utils.artifacts import RunArtifacts


def run_oracles():
    ring = ModRing(2, 1)
    inputs = list(product((0, 1), repeat=2))
    affine_tables = affine_boolean_tables(2)
    gates = {}
    for kind in ("and", "xor", "nand", "not_x"):
        network = boolean_gate_network(kind)
        gates[kind] = [network(vector, ring)[0] for vector in inputs]
    target_and = [x * y for x, y in inputs]
    target_nand = [1 - x * y for x, y in inputs]
    assert gates["and"] == target_and and gates["nand"] == target_nand

    nand = boolean_gate_network("nand")

    def n(a, b):
        return nand([a, b], ring)[0]

    circuit_outputs = []
    for x, y in inputs:
        first = n(x, y)
        circuit_outputs.append(n(n(x, first), n(y, first)))
    assert circuit_outputs == [x ^ y for x, y in inputs]

    fitted = {}
    for family in ("affine", "scalar", "bilinear"):
        space = ModelSpace(family, input_width=2)
        trainer = Trainer(space, ring, ExactBruteForce())
        state = trainer.fit(boolean_data("and"), budget=ring.modulus**space.parameter_count)
        fitted[family] = {"best_loss": state.best_loss, "parameters": state.best_parameters,
                          "full_evaluations": state.full_evaluations}
    digitwise_tables = set()
    for outputs in product((0, 1), repeat=4):
        model = DigitwiseTFunction(2, [dict(zip(inputs, outputs))])
        digitwise_tables.add(tuple(model(vector, ring) for vector in inputs))
    return {
        "inputs": inputs, "manual_gates": gates,
        "unary_boolean_maps": [list(values) for values in product((0, 1), repeat=2)],
        "affine_table_count": len(affine_tables), "all_boolean_table_count": 16,
        "M3_truth_table_coverage": len(digitwise_tables), "M3_table_parameter_count": 4,
        "best_M1_AND_truth_table_gap": best_truth_table_gap(target_and, affine_tables),
        "best_M1_NAND_truth_table_gap": best_truth_table_gap(target_nand, affine_tables),
        "four_NAND_XOR_outputs": circuit_outputs,
        "constructive_gate_complexity": {"not": 1, "and": 2, "xor": 4,
                                          "meaning": "number of NAND gates; each gate uses a fresh accumulator"},
        "exhaustive_fitting": fitted,
        "sage": verify_sage(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="results")
    args = parser.parse_args()
    run = RunArtifacts("math_oracles", {"p": 2, "L": 1, "stage": "A"}, args.output_root)
    result = run_oracles()
    run.log(result)
    path = run.finish(result, {"source": "complete F_2 truth tables", "external_data": False})
    print(json.dumps({"results": str(path), **result}, indent=2))


if __name__ == "__main__":
    main()
