import json
from dataclasses import asdict
from ultraopt.config import Config
from ultraopt.utils.logging import write_json
from ultraopt.analysis.aggregate import aggregate
from ultraopt.analysis.statistics import paired


def test_lr_selection_uses_validation_only(tmp_path):
    for i, lr in enumerate(Config().pilot_lr_candidates):
        directory = tmp_path/f"run{i}"
        cfg = asdict(Config(lr=lr))
        write_json(directory/"manifest.json", {"config": cfg, "data_sha": "same", "source_sha": "same", "kind": "train", "status": "completed"})
        write_json(directory/"results.json", {"budget_completed": True, "validation": {"nll": 2+i}, "test": {"nll": 10-i}, "elapsed": 1., "tokens": cfg["token_budget"]})
    result = aggregate(tmp_path, tmp_path/"summary.json")
    assert result["pilot_searches"][0]["selected_lr"] == Config().pilot_lr_candidates[0]
    assert result["pilot_searches"][0]["equal_lr_budget_complete"]


def test_pairing_by_seed_not_position():
    result = paired({71: 1., 72: 2., 73: 3.}, {73: 2., 71: 0., 72: 1.})
    assert result["difference_A_minus_B"]["mean"] == 1.
    assert result["exact_sign_flip_p_two_sided"] == .25


def test_different_hardware_not_pooled(tmp_path):
    cfg = asdict(Config())
    for i, gpu in enumerate(["A100", "H100"]):
        directory = tmp_path/f"run{i}"
        write_json(directory/"manifest.json", {"config": cfg, "data_sha": "same", "source_sha": "same", "kind": "train", "status": "completed", "environment": {"gpu": {"name": gpu}}})
        write_json(directory/"results.json", {"budget_completed": True, "validation": {"nll": 2.}, "test": {"nll": 2.}, "elapsed": 1., "tokens": cfg["token_budget"]})
    result = aggregate(tmp_path, tmp_path/"summary.json")
    assert len(result["summaries"]) == 2


def test_crash_tail_recoverable_but_complete_corruption_is_not(tmp_path):
    import pytest
    from ultraopt.analysis.run_reader import read_events
    write_json(tmp_path/"manifest.json", {"status": "running"})
    (tmp_path/"metrics.jsonl").write_text('{"event":"train","step":1}\n{"event":')
    with pytest.warns(RuntimeWarning, match="incomplete crash-tail"):
        assert read_events(tmp_path) == [{"event": "train", "step": 1}]
    (tmp_path/"metrics.jsonl").write_text('{"event":\n')
    with pytest.raises(json.JSONDecodeError):
        read_events(tmp_path)


def test_all_plots_from_nonempty_fixture_logs(tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    from ultraopt.analysis.plots import plots
    directory = tmp_path/"fixture"
    write_json(directory/"manifest.json", {"kind": "train", "status": "completed", "config": asdict(Config())})
    event = {"event": "train", "step": 1, "tokens": 10, "elapsed": 1., "peak_cuda_allocated_bytes": 1024,
             "updates": [{"rms": .01}], "validation": {"nll": 2.}}
    (directory/"metrics.jsonl").write_text(json.dumps(event)+"\n")
    write_json(directory/"results.json", {"budget_completed": True, "validation": {"nll": 2.}})
    write_json(directory/"stage2_summary.json", {"mean_heldout_frobenius": {"random_tree": .4}, "rows": [{"tree": "random_tree", "heldout_relative_frobenius": .4}]})
    plots(tmp_path, tmp_path/"figures")
    assert len(list((tmp_path/"figures").glob("*.png"))) == 8
