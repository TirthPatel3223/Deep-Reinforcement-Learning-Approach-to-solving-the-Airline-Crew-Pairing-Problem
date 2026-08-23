"""Parsing helpers for the trainer's events.jsonl (shared by server & export)."""
from __future__ import annotations

import json
from pathlib import Path


def read_events(path: Path, offset: int = 0, limit: int = 5000) -> tuple[list[dict], int]:
    """Return (records, new_offset) reading line-delimited JSON from byte
    `offset`. Replay records are large; callers can filter by kind."""
    if not path.exists():
        return [], offset
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        fh.seek(offset)
        for _ in range(limit):
            line = fh.readline()
            if not line or not line.endswith("\n"):   # partial write: stop
                break
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
        new_offset = fh.tell() - (len(line) if line and not line.endswith("\n") else 0)
    return records, new_offset


def list_runs(log_root: Path) -> list[dict]:
    runs = []
    if not log_root.exists():
        return runs
    for d in sorted(log_root.iterdir()):
        ev = d / "events.jsonl"
        if ev.exists():
            runs.append({"name": d.name, "mtime": ev.stat().st_mtime,
                         "size": ev.stat().st_size})
    return runs


def latest_replays(path: Path, max_records: int = 20) -> list[dict]:
    """All replay records (small count; each holds a full episode trace)."""
    out = []
    records, _ = read_events(path, 0, limit=10_000_000)
    for r in records:
        if r.get("kind") == "replay":
            out.append(r)
    return out[-max_records:]
