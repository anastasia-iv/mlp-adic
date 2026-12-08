import importlib.metadata
import platform
import subprocess
import torch


def environment(device="cpu"):
    packages = {}
    for package in ("torch", "transformers", "peft", "accelerate", "datasets", "huggingface-hub", "numpy", "safetensors", "PyYAML", "tokenizers", "fsspec", "pyarrow"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    result = {"platform": platform.platform(), "python": platform.python_version(), "packages": packages, "cuda_build": torch.version.cuda,
              "torch_Muon_available": hasattr(torch.optim, "Muon"), "device": str(device)}
    try:
        result["git"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        result["git_status"] = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except subprocess.CalledProcessError:
        result["git"] = None
    if torch.device(device).type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["gpu"] = {key: str(getattr(props, key, None)) for key in ("name", "uuid", "total_memory", "major", "minor")}
    return result
