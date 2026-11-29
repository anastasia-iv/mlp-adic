"""Transparent operation-cost formulas, not measurements from a profiler."""


def operation_count(space):
    """Count binary ring additions/multiplications in the implemented formula.

    Includes multiplication by a residual scale and Horner's zero initializer;
    excludes reductions, indexing, validation, Python construction and loss.
    """
    n, d, depth = space.input_width, space.width, space.depth
    if space.family == "affine":
        return 2 * n
    if space.family == "polynomial":
        return 6 if n == 1 else 2*n + 3*n*(n+1)//2
    if space.family == "bilinear":
        return 6 * n + 2
    if space.family == "scalar":
        return 2*d*n + 2*(depth-1)*d*d + depth*d + 2*d
    if space.family == "gated":
        return 2*d*n + depth*(8*d*d + 3*d) + 2*d
    raise ValueError("unknown model family")
