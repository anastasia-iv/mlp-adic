from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padic_nn.arithmetic.sage_bridge import verify_sage
from padic_nn.utils.artifacts import environment

report = environment()
report["sage"] = verify_sage()
try:
    import torch
    report["torch"] = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(),
                       "cuda_version": torch.version.cuda, "int64_cuda_kernel": "not probed"}
except ImportError:
    report["torch"] = None
print(json.dumps(report, indent=2))
