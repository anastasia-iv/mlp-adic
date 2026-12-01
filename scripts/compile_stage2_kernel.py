"""Offline A100 PTX compilation ONLY; no GPU, driver initialization or launch.

Use CUDA_VISIBLE_DEVICES="" TRITON_CACHE_DIR=/tmp/padic-triton-offline
python scripts/compile_stage2_kernel.py. This does not certify CUDA correctness.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))


def main():
    import torch
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from padic_nn.phase2.triton_int8 import _dot
    if torch.cuda.is_initialized():
        raise RuntimeError("offline check must not use an initialized CUDA context")
    for q, k in ((16, 33), (243, 512), (256, 131071)):
        kernel = triton.compile(ASTSource(_dot, {"X": "*i8", "W": "*i8", "Y": "*i64"},
                                          {"B": 3, "O": 4, "K": k, "Q": q, "BM": 32, "BN": 32, "BK": 32}),
                                target=GPUTarget("cuda", 80, 32))
        if not kernel.asm.get("ptx"):
            raise AssertionError("PTX missing")
        print(f"sm80 PTX compiled: q={q}, K={k}; GPU launched=False")
    if torch.cuda.is_initialized():
        raise AssertionError("CUDA context initialized unexpectedly")


if __name__ == "__main__":
    main()
