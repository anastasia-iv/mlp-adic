"""Optional, independent SageMath checks. Never claim parity when skipped."""


def verify_sage(p: int = 2, precision: int = 4) -> dict:
    try:
        from sage.all import IntegerModRing, Zp
    except ImportError:
        return {"status": "unavailable", "reason": "SageMath is not installed"}
    from .ring import ModRing

    ring = ModRing(p, precision)
    residues = IntegerModRing(ring.modulus)
    fixed = Zp(p, prec=precision, type="fixed-mod")
    comparisons = 0
    for x in range(ring.modulus):
        for y in range(ring.modulus):
            assert ring.add(x, y) == int(residues(x) + residues(y))
            assert ring.mul(x, y) == int(residues(x) * residues(y))
            assert ring.mul(x, y) == int((fixed(x) * fixed(y)).lift())
            comparisons += 3
    return {"status": "passed", "comparisons": comparisons}
