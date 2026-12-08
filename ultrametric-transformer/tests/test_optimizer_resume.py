import copy
import torch
import pytest
from dataclasses import replace
from ultraopt.optim.ultra_adamw import UltrametricAdamW
from ultraopt.models.parameter_groups import select_parameters
from ultraopt.train.engine import train
from test_data_isolation import make_cache
from conftest import tiny_model


def test_row_operator_state_resume():
    p = torch.nn.Parameter(torch.randn(8, 5))
    optimizer = UltrametricAdamW([p])
    optimizer.state[p]["row_operators"] = [{"start": 0, "stop": 8, "p": 2, "addresses": torch.arange(8),
                                           "operator": {"kind": "hierarchical", "gains": torch.tensor([1., .5, 2., 3.])}}]
    p.grad = torch.randn_like(p)
    optimizer.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = UltrametricAdamW([q])
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(p, q, atol=0, rtol=0)


def test_true_qwen_cpu_training_resume(tmp_path):
    cfg = make_cache(tmp_path)
    cfg.optimizer = "ultra_adamw"
    def components():
        return select_parameters(tiny_model(), [0], ["q_proj"])
    full = train(cfg, components=components(), root=tmp_path/"runs")
    partial = train(cfg, stop_after_steps=1, components=components(), root=tmp_path/"runs")
    resumed = train(cfg, resume=partial["run_dir"]+"/last.pt", components=components(), root=tmp_path/"runs")
    assert resumed["tokens"] == cfg.token_budget == full["tokens"]
    assert resumed["validation"] == full["validation"]
    a = torch.load(full["run_dir"]+"/last.pt", weights_only=False)
    b = torch.load(resumed["run_dir"]+"/last.pt", weights_only=False)
    for name in a["trainable"]:
        torch.testing.assert_close(a["trainable"][name], b["trainable"][name], atol=0, rtol=0)
    import json
    from pathlib import Path
    from ultraopt.utils.logging import sha
    checksums = json.loads((Path(partial["run_dir"])/"checksums.json").read_text())
    assert all(sha(Path(partial["run_dir"])/name) == value for name, value in checksums.items())
    from ultraopt.analysis.run_reader import read_events
    events = read_events(resumed["run_dir"])
    assert [r["step"] for r in events if r["event"] == "train"] == list(range(1, full["step"]+1))
    assert events[-1]["event"] == "final" and events[-1]["tokens"] == cfg.token_budget
    moved = tmp_path/"moved-runs"
    (tmp_path/"runs").rename(moved)
    portable_events = read_events(moved/Path(resumed["run_dir"]).name)
    assert portable_events == events


@pytest.mark.parametrize("mode", ["fixed_A", "train_AB"])
def test_lora_training_resume(tmp_path, mode):
    cfg = replace(make_cache(tmp_path), optimizer="ultra_adamw", mode=mode, rank=4)
    def components():
        return select_parameters(tiny_model(), [0], ["q_proj"], mode=mode, rank=4, alpha=cfg.lora_alpha, seed=cfg.seed)
    full = train(cfg, components=components(), root=tmp_path/"runs")
    partial = train(cfg, stop_after_steps=1, components=components(), root=tmp_path/"runs")
    resumed = train(cfg, resume=partial["run_dir"]+"/last.pt", components=components(), root=tmp_path/"runs")
    assert full["validation"] == resumed["validation"]


def test_wall_stop_is_not_token_completion(tmp_path):
    cfg = replace(make_cache(tmp_path), wall_budget_seconds=1e-9)
    result = train(cfg, components=select_parameters(tiny_model(), [0], ["q_proj"]), root=tmp_path/"runs")
    assert result["termination"] == "wall_budget" and result["budget_completed"]
    assert not result["token_budget_completed"] and result["wall_budget_overshoot_seconds"] > 0


def test_confirmation_fails_without_real_gates(tmp_path):
    cfg = replace(make_cache(tmp_path), stage="confirm")
    with pytest.raises(ValueError, match="Stage-0"):
        train(cfg, components=select_parameters(tiny_model(), [0], ["q_proj"]), root=tmp_path/"runs")


def test_completed_checkpoint_cannot_create_duplicate_result(tmp_path):
    cfg = make_cache(tmp_path)
    def components():
        return select_parameters(tiny_model(), [0], ["q_proj"])
    full = train(cfg, components=components(), root=tmp_path/"runs")
    with pytest.raises(ValueError, match="already completed"):
        train(cfg, components=components(), resume=full["run_dir"]+"/last.pt", root=tmp_path/"runs")
