"""Document-disjoint local corpus; one sequence/document, no cross-doc KV reuse."""

import json
from pathlib import Path
from .artifacts import digest, write_json, seal, verify

SPLITS = ("train", "calibration", "validation", "test")


def prepare(records, output, provenance):
    output = Path(output)
    cleaned, owners, ids, documents = [], {}, set(), {}
    for row in records:
        if not {"id", "document", "text"} <= row.keys() or not all(
            isinstance(row[k], str) and row[k] for k in ("id", "document", "text")
        ):
            raise ValueError("each record needs nonempty id/document/text strings")
        text_hash = digest(" ".join(row["text"].split()))
        split = row.get("split")
        if split is None:
            u = int(digest(row["document"])[:8], 16) / 2**32
            split = (
                "train"
                if u < 0.7
                else "calibration"
                if u < 0.8
                else "validation"
                if u < 0.9
                else "test"
            )
        if split not in SPLITS or row["id"] in ids:
            raise ValueError("invalid split or duplicate source ID")
        if text_hash in owners:
            if owners[text_hash] != split:
                raise ValueError("duplicate text leakage across splits")
            continue
        if row["document"] in documents and documents[row["document"]] != split:
            raise ValueError("document leakage across splits")
        ids.add(row["id"])
        owners[text_hash] = split
        documents[row["document"]] = split
        cleaned.append(dict(row, split=split, text_hash=text_hash))
    if {r["split"] for r in cleaned} != set(SPLITS):
        raise ValueError("all four disjoint corpus splits required")
    output.mkdir(parents=True, exist_ok=False)
    (output / "documents.jsonl").write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in sorted(cleaned, key=lambda r: r["id"])
        )
    )
    write_json(
        output / "manifest.json",
        {
            "status": "completed",
            "provenance": provenance,
            "counts": {s: sum(r["split"] == s for r in cleaned) for s in SPLITS},
            "split_policy": "explicit provided split or document-hash 70/10/10/10; reject cross-split duplicate text/document",
        },
    )
    seal(output)
    return output


def load_documents(directory, split=None):
    directory = Path(directory)
    verify(directory)
    rows = [
        json.loads(line)
        for line in (directory / "documents.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    if not rows:
        raise ValueError("empty requested corpus split")
    return rows
