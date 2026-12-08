import re
import torch
from .head_layout import head_layout, verify_rope


def select_parameters(model, layers, projections=("q_proj",), mode="dense_selected", rank=16, alpha=32, seed=0, p=2):
    verify_rope()
    config = model.config
    if len(set(layers)) != len(layers) or any(not 0 <= k < config.num_hidden_layers for k in layers):
        raise ValueError("invalid/duplicate selected layer; never silently skip layers")
    if not set(projections) <= {"q_proj", "k_proj"}:
        raise ValueError("v/o/MLP require separately justified layouts, not the q/k tree")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = [f"model.layers.{k}.self_attn.{projection}" for k in layers for projection in projections]
    if mode == "dense_selected":
        for name in modules:
            model.get_submodule(name).weight.requires_grad_(True)
    elif mode in {"fixed_A", "train_AB"}:
        from peft import LoraConfig, get_peft_model
        regex = "(?:"+"|".join(re.escape(n) for n in modules)+")"
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.,
                                                target_modules=regex, bias="none", task_type="CAUSAL_LM"))
        generator = torch.Generator().manual_seed(seed)
        for _, module in model.named_modules():
            if not hasattr(module, "lora_A"):
                continue
            A, B = module.lora_A["default"].weight, module.lora_B["default"].weight
            if rank > A.shape[1]:
                raise ValueError("LoRA rank exceeds input dimension")
            with torch.no_grad():
                basis, _ = torch.linalg.qr(torch.randn((A.shape[1], rank), generator=generator))
                A.copy_(basis.T)
                B.zero_()
            A.requires_grad_(mode == "train_AB")
    else:
        raise ValueError("mode must be dense_selected, fixed_A or train_AB")
    groups, blocks = [], {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dtype != torch.float32:
            raise TypeError("trainable parameters must have FP32 storage")
        groups.append({"params": [parameter], "name": name})
        if mode == "dense_selected" or ".lora_B." in name:
            projection = next(k for k in projections if f".{k}." in name)
            blocks[name] = head_layout(config, projection, parameter.shape, p)
    if not groups or not blocks:
        raise ValueError("no matching trainable matrices")
    return model, groups, blocks
