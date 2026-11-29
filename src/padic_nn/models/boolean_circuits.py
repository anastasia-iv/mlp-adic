"""Compile finite NAND circuits to widening M2 residual networks over F_2."""

from .affine import AffineLayer
from .gated_resnet import GatedBlock, GatedResNet


def compile_nand_circuit(input_width, gates, outputs):
    """Gate i appends NAND(wire_a, wire_b) to a fresh zero accumulator.

    This construction proves a bounded result: g NAND gates use hidden width
    n+g and g residual blocks, with one bilinear gate per block. Dense storage
    is deliberately not claimed to be cost optimal.
    """
    if input_width < 1:
        raise ValueError("at least one input is required")
    width = input_width + len(gates)
    encoder = AffineLayer([[int(row == column) for column in range(input_width)]
                           for row in range(width)], [0] * width)
    blocks = []
    for index, (left, right) in enumerate(gates):
        if not 0 <= left < input_width + index or not 0 <= right < input_width + index:
            raise ValueError("NAND circuit references a future or missing wire")
        u = [[int(j == left) for j in range(width)]]
        v = [[int(j == right) for j in range(width)]]
        output = [[int(j == input_width + index)] for j in range(width)]
        blocks.append(GatedBlock(u, [0], v, [0], [[0] * width], [1], output))
    if not outputs or any(not 0 <= output < width for output in outputs):
        raise ValueError("invalid output wires")
    decoder = AffineLayer([[int(j == output) for j in range(width)] for output in outputs],
                          [0] * len(outputs))
    return GatedResNet(encoder, blocks, decoder)
