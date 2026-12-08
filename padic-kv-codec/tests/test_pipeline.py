"""CPU smoke for the real entry-point logic; tiny RANDOM model, not Qwen quality."""

import copy
import json
import pytest
import torch
from padic_kv.artifacts import source_hash, write_json, read_json, verify
from padic_kv.data import prepare, load_documents
from padic_kv.fitting import fit_codec
from padic_kv.codecs import DigitCodec
from padic_kv.allocation import allocate, fit_allocation
from padic_kv.ragged import pack_ragged
from padic_kv.math import Ring
from padic_kv.packing import plane_bytes
from padic_kv.statistics import paired_nll_bootstrap


def test_fit_resume_matches_uninterrupted():
    torch.manual_seed(7)
    codec = DigitCodec(2, 3, 2, 4, 2.0, 0.5)
    other = copy.deepcopy(codec)
    x = torch.randn(23, 4)
    validation = torch.randn(9, 4)
    full = fit_codec(codec, x, validation, steps=6, batch_size=7, seed=8)
    partial = fit_codec(
        other, x, validation, steps=6, batch_size=7, seed=8, stop_after=3
    )
    resumed = fit_codec(
        other, x, validation, steps=6, batch_size=7, seed=8, state=partial["state"]
    )
    assert full["history"] == resumed["history"]
    for a, b in zip(codec.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError):
        fit_codec(other, x, validation, split="test")


@pytest.mark.parametrize("p", [2, 3, 5])
def test_ragged_true_byte_budget(p):
    ring = Ring(p, 4)
    z = torch.randint(ring.q, (5, 9))
    levels = [0, 1, 2, 4, 3]
    packet = pack_ragged(z, ring, levels)
    expected = torch.stack([ring.project(row, k) for row, k in zip(z, levels)])
    assert torch.equal(packet.unpack(), expected)
    assert packet.bytes_used() == sum(levels) * plane_bytes(p, 9) + 9 * len(levels)
    errors = torch.rand(5, 5)
    for method in ("greedy", "uniform", "random"):
        result = allocate(errors, plane_bytes(p, 9), packet.bytes_used(), method=method)
        assert result["allocated_bytes"] == packet.bytes_used()
    with pytest.raises(ValueError):
        allocate(errors, 1, 100, split="test")


def test_no_document_or_text_leakage(tmp_path):
    rows = [
        {"id": str(i), "document": str(i), "split": s, "text": s + " unique text"}
        for i, s in enumerate(("train", "calibration", "validation", "test"))
    ]
    prepare(rows, tmp_path / "corpus", {"source": "unit test"})
    assert len(load_documents(tmp_path / "corpus")) == 4
    rows[-1]["text"] = rows[0]["text"]
    with pytest.raises(ValueError, match="leakage"):
        prepare(rows, tmp_path / "bad", {})


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, **kwargs):
        return {
            "input_ids": torch.tensor(
                [
                    [
                        2 + (ord(c) % 45)
                        for c in text[: kwargs.get("max_length", len(text))]
                    ]
                ]
            )
        }

    def batch_decode(self, tokens, **kwargs):
        return [" ".join(map(str, row.tolist())) for row in tokens]


@pytest.mark.parametrize("kind", ["c0", "c1", "c2", "residual_vq", "uniform2", "pq"])
def test_end_to_end_tiny_random_qwen_pipeline(tmp_path, monkeypatch, kind):
    pytest.importorskip("transformers")
    from test_qwen_cache import model
    from padic_kv.capture import capture
    from padic_kv.bank import fit_bank, load_bank
    from padic_kv.evaluation import offline, evaluation_identity
    from padic_kv.inference import run_nll, run_generation

    m = model()
    monkeypatch.setattr(
        "padic_kv.capture.load_model", lambda *a, **kw: (m, TinyTokenizer())
    )
    monkeypatch.setattr(
        "padic_kv.inference.load_model", lambda *a, **kw: (m, TinyTokenizer())
    )
    certificate = tmp_path / "math.json"
    write_json(
        certificate,
        {
            "status": "passed",
            "source_hash": source_hash(),
            "torch": str(torch.__version__),
            "test_fixture": True,
        },
    )
    rows = [
        {
            "id": s + str(i),
            "document": s + str(i),
            "split": s,
            "text": s + str(i) + " unique",
        }
        for s in ("train", "calibration", "validation", "test")
        for i in range(2)
    ]
    corpus = str(prepare(rows, tmp_path / "corpus", {"source": "tiny random smoke"}))
    base = {
        "model": "tiny-random-qwen-unit-test",
        "revision": "unit-test",
        "dtype": "fp32",
        "corpus": corpus,
        "max_tokens": 6,
    }
    captured = str(
        capture(
            dict(base, layers=[0], seed=0), tmp_path / "capture", certificate, "cpu"
        )
    )
    cfg = {
        "capture": captured,
        "seed": 0,
        "max_train_vectors": 12,
        "max_validation_vectors": 8,
        "codec": {
            "kind": kind,
            "p": 2,
            "L": 3,
            "m": 2,
            "C": "train_max_norm",
            "rho": 0.5,
        },
        "fitting": {"steps": 2, "batch_size": 4, "lr": 0.01},
    }
    trained = str(fit_bank(cfg, tmp_path / "bank", certificate))
    assert verify(trained)
    _, loaded = load_bank(trained)
    assert len(loaded.codecs) == 4
    fit_bank(cfg, trained, certificate, resume=True)
    metrics = offline(
        {"capture": captured, "bank": trained, "split": "validation", "max_queries": 3},
        tmp_path / "offline",
        certificate,
    )
    assert len(read_json(metrics / "metrics.json")["records"]) == 6
    eval_config = dict(base, bank=trained, split="validation", max_documents=2)
    nll = run_nll(eval_config, tmp_path / "nll", certificate)
    result = read_json(nll / "metrics.json")
    assert result["tokens_predicted"] == 10 and result["token_weighted_nll"] > 0
    assert (
        paired_nll_bootstrap(result["records"], replicates=25)["independent_documents"]
        == 2
    )
    generation = run_generation(
        dict(eval_config, batch_size=4, new_tokens=3),
        tmp_path / "generation",
        certificate,
    )
    assert read_json(generation / "metrics.json")["records"][0]["batch_size"] == 2
    if kind not in ("uniform2", "pq"):
        policy = fit_allocation(
            {
                "capture": captured,
                "bank": trained,
                "reference_tokens": 6,
                "budget_bytes": 100000,
            },
            tmp_path / "adaptive",
            certificate,
        )
        _, bank = load_bank(trained, policy=policy / "policy.json")
        assert bank.policy_tensors[0].numel() == 4
    selection = tmp_path / "selection.json"
    write_json(
        selection,
        {
            "status": "frozen_before_test",
            "evaluation_identity": evaluation_identity(eval_config),
        },
    )
    test_config = dict(eval_config, split="test", selection=str(selection))
    run_nll(test_config, tmp_path / "final_test", certificate)
    with pytest.raises(FileExistsError):
        run_nll(test_config, tmp_path / "repeat_test", certificate)
    with pytest.raises(ValueError):
        run_nll(dict(test_config, max_tokens=5), tmp_path / "bad_test", certificate)
    if kind == "c1":
        from padic_kv.ruler import run_ruler

        monkeypatch.setattr(
            "padic_kv.ruler.load_model", lambda *a, **kw: (m, TinyTokenizer())
        )
        tasks = tmp_path / "ruler.jsonl"
        tasks.write_text(
            json.dumps(
                {
                    "index": 0,
                    "input": "abc",
                    "outputs": ["SECRET_ANSWER"],
                    "answer_prefix": ":",
                }
            )
            + "\n"
        )
        ruler = run_ruler(
            dict(
                base,
                bank=trained,
                tasks=str(tasks),
                task="unit_task",
                new_tokens=2,
                max_tokens=4,
            ),
            tmp_path / "ruler",
            certificate,
        )
        prediction = json.loads((ruler / "unit_task.jsonl").read_text())
        assert (
            prediction["input"] == "abc:"
            and prediction["outputs"] == ["SECRET_ANSWER"]
            and prediction["pred"]
        )
        with pytest.raises(ValueError, match="NEVER silently truncate"):
            run_ruler(
                dict(
                    base, tasks=str(tasks), task="unit_task", new_tokens=2, max_tokens=3
                ),
                tmp_path / "ruler_too_short",
                certificate,
            )


def test_bootstrap_clusters_documents():
    rows = [
        {
            "document": "a",
            "loss_sum": 2.0,
            "reference_loss_sum": 1.0,
            "tokens_predicted": 2,
        },
        {
            "document": "a",
            "loss_sum": 3.0,
            "reference_loss_sum": 2.0,
            "tokens_predicted": 2,
        },
        {
            "document": "b",
            "loss_sum": 5.0,
            "reference_loss_sum": 4.0,
            "tokens_predicted": 2,
        },
    ]
    result = paired_nll_bootstrap(rows, replicates=50)
    assert result["independent_documents"] == 2 and result["nll_gap"] == 0.5
