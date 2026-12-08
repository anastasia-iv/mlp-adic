from dataclasses import replace
import json
import torch
import pytest
from conftest import tiny_model
from test_data_isolation import make_cache
from ultraopt.models.parameter_groups import select_parameters
from ultraopt.train.engine import train
from ultraopt.diagnostics.study import study
from ultraopt.diagnostics.sample_gradients import sample_moments
from ultraopt.diagnostics.tree_builder import make_tree
from ultraopt.data.packing import load_split, take_batch, loss_tokens
from ultraopt.train.evaluate import nll_sum


def components():
    return select_parameters(tiny_model(), [0], ["q_proj"])


def test_per_example_moment_and_rng_preserved(tmp_path):
    cfg = make_cache(tmp_path)
    model, groups, blocks = components()
    data = load_split(cfg.data_dir, "calibration")
    state = torch.get_rng_state().clone()
    C, cross = sample_moments(model, groups, blocks, data, [0, 1], "cpu", "fp32")
    assert torch.equal(state, torch.get_rng_state()) and model.training
    p = groups[0]["params"][0]
    grads = []
    for i in [0, 1]:
        b = take_batch(data, [i], "cpu")
        grads.append(torch.autograd.grad(nll_sum(model, b)/loss_tokens(b), p)[0].double())
    expected = sum(g[:8]@g[:8].T for g in grads)/(2*p.shape[1])
    torch.testing.assert_close(next(iter(C.values())), expected, atol=1e-14, rtol=1e-12)
    assert not p.grad


def test_complete_diagnostic_cpu_smoke(tmp_path):
    cfg = replace(make_cache(tmp_path), optimizer="adamw", token_budget=28, diagnostic_checkpoints=[0, 1, 2])
    trajectory = train(cfg, components=components(), root=tmp_path/"runs")
    result = study(cfg, trajectory["run_dir"], components=components(), root=tmp_path/"runs")
    summary = json.loads(open(result["run_dir"]+"/stage2_summary.json").read())
    assert summary["checkpoint_count"] == 3
    assert len({r["tree_seed"] for r in summary["rows"] if r["tree"] == "random_tree"}) == 5
    assert {"natural_rope", "contiguous_haar_tree", "balanced_gradient_tree", "full_row_second_moment"} <= set(summary["mean_heldout_frobenius"])
    assert {"diagonal_budget", "head_block"} <= set(summary["mean_heldout_frobenius"])
    assert all("heldout_action_error" in row and "validation" in row for row in summary["rows"])
    assert all(abs(sum(row["band_energy_fraction"])-1) < 1e-10 for row in summary["rows"] if "band_energy_fraction" in row)


def test_balanced_deterministic_degenerate():
    C = torch.eye(8, dtype=torch.float64)
    a = make_tree("balanced_gradient_tree", 8, C=C, seed=7)
    b = make_tree("balanced_gradient_tree", 8, C=C, seed=7)
    assert torch.equal(a, b) and sorted(a.tolist()) == list(range(8))


def test_diagnostic_rejects_changed_trajectory_source(tmp_path):
    from pathlib import Path
    cfg = replace(make_cache(tmp_path), optimizer="adamw")
    trajectory = train(cfg, components=components(), root=tmp_path/"runs")
    path = Path(trajectory["run_dir"])/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_sha"] = "changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="source code changed"):
        study(cfg, trajectory["run_dir"], components=components(), root=tmp_path/"runs")
