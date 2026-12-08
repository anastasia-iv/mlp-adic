import pytest
import torch
from transformers import Qwen2Config
from ultraopt.models.head_layout import head_layout, verify_rope
from ultraopt.models.parameter_groups import select_parameters
from ultraopt.diagnostics.tree_builder import make_tree
from conftest import tiny_model


@pytest.mark.parametrize("hidden,heads,kv,dim", [(896, 14, 2, 64), (1536, 12, 2, 128)])
def test_real_qwen_layout(hidden, heads, kv, dim):
    cfg = Qwen2Config(hidden_size=hidden, num_attention_heads=heads, num_key_value_heads=kv)
    assert head_layout(cfg, "q_proj", (hidden, hidden))[-1]["stop"] == hidden
    assert len(head_layout(cfg, "k_proj", (kv*dim, hidden))) == kv
    addresses = make_tree("natural_rope", dim)
    for i in range(dim//2):
        assert int(addresses[i] % (dim//2)) == int(addresses[i+dim//2] % (dim//2))
    with pytest.raises(ValueError):
        head_layout(cfg, "q_proj", (hidden, hidden), p=3)
    verify_rope()


def test_dense_and_fixed_A_selection():
    dense, groups, blocks = select_parameters(tiny_model(), [0], ["q_proj"])
    assert sum(p.numel() for p in dense.parameters() if p.requires_grad) == 16*16
    model, groups, blocks = select_parameters(tiny_model(), [0], ["q_proj"], "fixed_A", rank=4)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 16*4
    for name, p in model.named_parameters():
        if "lora_A" in name:
            assert not p.requires_grad
            torch.testing.assert_close(p@p.T, torch.eye(4), atol=3e-7, rtol=3e-7)
    assert len(blocks) == 1


def test_dry_parameter_count(monkeypatch):
    from ultraopt.models.loader import dry_plan
    from ultraopt.config import Config
    from transformers import AutoConfig
    model = tiny_model()
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **k: model.config)
    plan = dry_plan(Config(layers=[0]))
    assert plan["estimated_model_parameters"] == sum(p.numel() for p in model.parameters())
    assert plan["trainable_parameters"] == 256
    cfg = Config(layers=[0], optimizer="muon")
    muon = dry_plan(cfg)
    assert muon["optimizer_state_bytes_lower_bound"] == 4*256
    assert muon["adam_like_state_bytes_lower_bound"] is None


def test_loader_frozen_backbone_nonreentrant_checkpoint(monkeypatch):
    from ultraopt.models.loader import load_model
    from ultraopt.config import Config
    from ultraopt.train.evaluate import nll_sum
    from transformers import AutoModelForCausalLM
    def pretrained(*args, **kwargs):
        assert kwargs["torch_dtype"] == torch.float32 and not kwargs["trust_remote_code"]
        return tiny_model()
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", pretrained)
    model, groups, _ = load_model(Config(layers=[0], precision="fp32"), "cpu")
    assert model.is_gradient_checkpointing
    ids = torch.tensor([[2, 4, 6, 8]])
    nll_sum(model, {"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)}).backward()
    assert all(g["params"][0].grad is not None and g["params"][0].grad.norm() > 0 for g in groups)
