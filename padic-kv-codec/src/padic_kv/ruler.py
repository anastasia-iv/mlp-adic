"""RULER JSONL prediction interoperability, not an unofficial score replica.

Contract audited against NVIDIA/RULER db43f92 scripts/pred/call_api.py.
Task generation and scoring stay upstream. Answers never enter the prompt.
"""

import json
import re
from pathlib import Path
import torch
from .artifacts import write_json, seal, sha
from .bank import load_bank, check_model_bank
from .evaluation import evaluation_run
from .model import load_model
from .inference import fresh_cache, generate_batch


def load_tasks(path):
    tasks = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    seen = set()
    for row in tasks:
        if (
            not isinstance(row.get("index"), int)
            or row["index"] in seen
            or not isinstance(row.get("input"), str)
        ):
            raise ValueError("RULER requires unique integer index and string input")
        if not isinstance(row.get("outputs"), list) or not all(
            isinstance(s, str) for s in row["outputs"]
        ):
            raise ValueError(
                "RULER outputs must be a list of strings (never used as model inputs)"
            )
        if not isinstance(row.get("answer_prefix", ""), str):
            raise ValueError("invalid answer_prefix")
        seen.add(row["index"])
    if not tasks:
        raise ValueError("empty RULER task file")
    return tasks


@torch.no_grad()
def run_ruler(config, output, certificate, device="cpu", allow_download=False):
    if not re.fullmatch("[A-Za-z0-9_-]+", config["task"]) or config["new_tokens"] < 1:
        raise ValueError("safe task name and positive decoding budget required")
    tasks = load_tasks(config["tasks"])
    output, split = evaluation_run(config, output, certificate, device)
    model, tokenizer = load_model(config, device, allow_download)
    if config.get("bank"):
        bm, bank = load_bank(
            config["bank"], device, config.get("k"), config.get("policy")
        )
        check_model_bank(config, bm)
        layers = bm["layers"]
    else:
        bank, layers = None, []
    predictions = []
    metrics = []
    for row in tasks:
        prompt = row["input"] + row.get("answer_prefix", "")
        ids = tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt", truncation=False
        )["input_ids"].to(device)
        if (
            ids.numel() == 0
            or ids.shape[-1] > config["max_tokens"]
            or ids.shape[-1] + config["new_tokens"]
            > model.config.max_position_embeddings
        ):
            raise ValueError(
                "RULER prompt exceeds declared/supported context; NEVER silently truncate benchmark prompts"
            )
        # Separate discarded warmup. No repeated-document cache reuse.
        if not predictions:
            warm = ids[:, : min(8, ids.shape[-1])]
            generate_batch(
                model,
                warm,
                torch.ones_like(warm),
                fresh_cache(model, bank, layers, ["warmup"]),
                2,
                device,
            )
        cache = fresh_cache(model, bank, layers, [str(row["index"])])
        tokens, measurement = generate_batch(
            model, ids, torch.ones_like(ids), cache, config["new_tokens"], device
        )
        text = tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
        predictions.append(dict(row, input=prompt, pred=text))
        metrics.append(
            {"index": row["index"], "prompt_tokens": ids.shape[-1], **measurement}
        )
    (output / f"{config['task']}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions)
    )
    write_json(
        output / "metrics.json",
        {
            "status": "predictions_exported_not_scored",
            "experiment": "C-E4-RULER",
            "split": split,
            "task_file_sha256": sha(config["tasks"]),
            "records": metrics,
            "ruler_revision": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
            "generation": "greedy fixed new_tokens, no chat template, no prompt truncation, no EOS early stop",
            "official_scoring": "Use pinned NVIDIA/RULER scripts/eval/evaluate.py. No quality score claimed by this exporter.",
        },
    )
    seal(output)
    return output
