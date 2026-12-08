import torch
from ..math.padic_addresses import depth


def verify_rope():
    # Check installed implementation, not just a remembered channel convention.
    from transformers.models.qwen2.modeling_qwen2 import rotate_half
    x = torch.arange(8, dtype=torch.float32)
    expected = torch.tensor([-4., -5., -6., -7., 0., 1., 2., 3.])
    if not torch.equal(rotate_half(x), expected):
        raise RuntimeError("Qwen RoPE layout changed; inspect it before using natural_rope")


def head_layout(config, projection, shape, p=2):
    if config.model_type != "qwen2" or projection not in {"q_proj", "k_proj"}:
        raise ValueError("main experiment supports verified Qwen2 q/k row blocks only")
    dim = getattr(config, "head_dim", None) or config.hidden_size//config.num_attention_heads
    heads = config.num_attention_heads if projection == "q_proj" else config.num_key_value_heads
    if shape[0] != heads*dim:
        raise ValueError("projection rows do not match configured Qwen heads")
    depth(dim, p)
    return [{"head": i, "start": i*dim, "stop": (i+1)*dim} for i in range(heads)]
