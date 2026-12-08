from dataclasses import replace
import os
import torch
import pytest
from conftest import tiny_model
from ultraopt.config import Config
from ultraopt.models.parameter_groups import select_parameters
from ultraopt.optim.baseline_factory import make_optimizer


def cfg(**kwargs):
    return replace(Config(model_revision="a"*40, data_revision="b"*40), **kwargs)


def test_incompatible_baselines_fail():
    p = torch.nn.Parameter(torch.ones(8, 3))
    with pytest.raises(ValueError, match="dense_selected"):
        make_optimizer(cfg(optimizer="muon", mode="fixed_A"), [{"params": [p]}])
    with pytest.raises(RuntimeError, match="baseline_repo"):
        make_optimizer(cfg(optimizer="soap"), [{"params": [p]}])
    with pytest.raises(ValueError, match="coupled"):
        make_optimizer(cfg(optimizer="sgd"), [{"params": [p]}])


def test_torch_muon_real_matrix():
    p = torch.nn.Parameter(torch.randn(8, 3))
    optimizer = make_optimizer(cfg(optimizer="muon"), [{"params": [p]}])
    for _ in range(3):
        p.grad = torch.randn_like(p)
        optimizer.step()
    assert torch.isfinite(p).all()


@pytest.mark.skipif(not os.environ.get("A1_SOAP_REPO"), reason="optional audited SOAP checkout not supplied")
def test_official_soap_resume():
    import copy
    c = cfg(optimizer="soap", baseline_repo=os.environ["A1_SOAP_REPO"])
    p = torch.nn.Parameter(torch.randn(8, 3))
    optimizer = make_optimizer(c, [{"params": [p]}])
    for _ in range(3):
        p.grad = torch.randn_like(p)
        optimizer.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = make_optimizer(c, [{"params": [q]}])
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(p, q, atol=0, rtol=0)


@pytest.mark.skipif(not os.environ.get("A1_POLORA_REPO"), reason="optional audited PoLoRA checkout not supplied")
def test_official_polora_real_peft():
    import copy
    c = cfg(optimizer="polora", mode="train_AB", weight_decay=0., baseline_repo=os.environ["A1_POLORA_REPO"])
    model, groups, _ = select_parameters(tiny_model(), [0], ["q_proj"], "train_AB", rank=4)
    optimizer = make_optimizer(c, groups, model)
    for _ in range(3):
        for g in groups:
            g["params"][0].grad = torch.randn_like(g["params"][0])
        optimizer.step()
    assert all(torch.isfinite(g["params"][0]).all() for g in groups)
    new_model, new_groups, _ = select_parameters(tiny_model(), [0], ["q_proj"], "train_AB", rank=4)
    for old, new in zip(groups, new_groups):
        new["params"][0].data.copy_(old["params"][0].data)
    resumed = make_optimizer(c, new_groups, new_model)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for old, new in zip(groups, new_groups):
        old["params"][0].grad = torch.randn_like(old["params"][0])
        new["params"][0].grad = old["params"][0].grad.clone()
    optimizer.step()
    resumed.step()
    for old, new in zip(groups, new_groups):
        torch.testing.assert_close(old["params"][0], new["params"][0], atol=0, rtol=0)


@pytest.mark.skipif(not os.environ.get("A1_SHAMPOO_REPO"), reason="optional audited Shampoo checkout not supplied")
def test_official_shampoo_matrix_resume():
    import copy
    c = cfg(optimizer="shampoo", baseline_repo=os.environ["A1_SHAMPOO_REPO"], baseline_options={"license_reviewed": True})
    p = torch.nn.Parameter(torch.randn(8, 3))
    optimizer = make_optimizer(c, [{"params": [p]}])
    for _ in range(3):
        p.grad = torch.randn_like(p)
        optimizer.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = make_optimizer(c, [{"params": [q]}])
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)


@pytest.mark.skipif(not os.environ.get("A1_POLORA_REPO"), reason="optional audited PoLoRA checkout not supplied")
def test_official_polora_true_lm_resume(tmp_path):
    from test_data_isolation import make_cache
    from ultraopt.train.engine import train
    c = replace(make_cache(tmp_path), optimizer="polora", mode="train_AB", rank=4,
                weight_decay=0., baseline_repo=os.environ["A1_POLORA_REPO"])
    def components():
        return select_parameters(tiny_model(), [0], ["q_proj"], "train_AB", rank=4, alpha=c.lora_alpha, seed=c.seed)
    full = train(c, components=components(), root=tmp_path/"runs")
    partial = train(c, components=components(), root=tmp_path/"runs", stop_after_steps=1)
    resumed = train(c, components=components(), root=tmp_path/"runs", resume=partial["run_dir"]+"/last.pt")
    assert full["validation"] == resumed["validation"]
