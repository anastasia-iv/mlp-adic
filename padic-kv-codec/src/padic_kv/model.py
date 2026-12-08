import re
from pathlib import Path
import torch


def load_model(config, device, allow_download=False):
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if transformers.__version__ != "5.3.0":
        raise ValueError("Qwen cache API audited for Transformers 5.3.0")
    if config["model"] not in (
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
    ) or not re.fullmatch("[a-f0-9]{40}", config["revision"]):
        raise ValueError("supported Qwen Base model and immutable SHA required")
    directory = Path(
        snapshot_download(
            config["model"],
            revision=config["revision"],
            local_files_only=not allow_download,
            allow_patterns=[
                "config.json",
                "tokenizer*",
                "vocab.json",
                "merges.txt",
                "*.safetensors",
                "*.safetensors.index.json",
            ],
        )
    )
    if directory.name != config["revision"]:
        raise ValueError("unexpected model revision")
    # Local snapshot prevents tokenizer compatibility helpers issuing extra Hub
    # metadata requests when local_files_only=True is passed with a remote name.
    tokenizer = AutoTokenizer.from_pretrained(
        directory, use_fast=True, local_files_only=True, trust_remote_code=False
    )
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(
        config.get("dtype", "fp32")
    )
    if dtype is None:
        raise ValueError("dtype must be fp32/bf16")
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        dtype=dtype,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="eager",
    )
    if model.config.model_type != "qwen2" or getattr(
        model.config, "use_sliding_window", False
    ):
        raise ValueError("non-sliding Qwen GQA required; this is NOT MLA")
    return model.eval().requires_grad_(False).to(device), tokenizer


def tokenize_document(tokenizer, record, max_tokens, device):
    if max_tokens < 2:
        raise ValueError("at least two tokens required")
    ids = tokenizer(
        record["text"],
        add_special_tokens=False,
        return_tensors="pt",
        truncation=True,
        max_length=max_tokens,
    )["input_ids"]
    if ids.shape[-1] < 2:
        raise ValueError("document too short for next-token evaluation")
    return ids.to(device)


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
