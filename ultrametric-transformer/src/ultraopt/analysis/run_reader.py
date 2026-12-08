"""Read complete training curves after resume without unpickling checkpoints."""
import json
from pathlib import Path
from ..utils.logging import sha


def read_events(directory, seen=None):
    directory = Path(directory).resolve()
    seen = set() if seen is None else seen
    if directory in seen:
        raise ValueError("cycle in resumed run ancestry")
    seen.add(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    rows = []
    if "parent_checkpoint" in manifest:
        checkpoint = Path(manifest["parent_checkpoint"])
        if not checkpoint.exists() and "parent_run" in manifest:
            parent_run, filename = manifest["parent_run"], manifest["parent_checkpoint_name"]
            if Path(parent_run).name != parent_run or Path(filename).name != filename:
                raise ValueError("invalid portable resume ancestor path")
            checkpoint = directory.parent/parent_run/filename
        if sha(checkpoint) != manifest["parent_checkpoint_sha256"]:
            raise ValueError("resume ancestor checkpoint checksum mismatch")
        parent = json.loads((checkpoint.parent/"manifest.json").read_text())
        if any(parent[k] != manifest[k] for k in ("config", "data_sha", "source_sha")):
            raise ValueError("incompatible resume ancestor manifest")
        step, tokens = manifest["resume_step"], manifest["resume_tokens"]
        for row in read_events(checkpoint.parent, seen):
            # Calibration at t prepares update t+1, so a saved step t must
            # not inherit calibration logged by a parent that continued later.
            if row.get("event") == "calibration":
                include = row["step"] < step
            else:
                include = row.get("step", step+1) <= step and row.get("tokens", tokens+1) <= tokens
            if include and row.get("event") != "final":
                rows.append(row)
    metrics = directory/"metrics.jsonl"
    if metrics.exists():
        lines = metrics.read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Only a final incomplete append in an unfinalized/crashed run
                # is recoverable. A malformed complete record is never hidden.
                if index == len(lines)-1 and not line.endswith("\n") and manifest["status"] in {"running", "failed"}:
                    import warnings
                    warnings.warn(f"ignoring incomplete crash-tail JSONL record: {metrics}", RuntimeWarning)
                else:
                    raise
    return rows
