"""Tests for the event-log tailer and the dashboard API surface."""
import json

import pytest

from viz.dashboard.replay import latest_replays, list_runs, read_events


def _write_events(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_read_events_tail_and_offset(tmp_path):
    p = tmp_path / "events.jsonl"
    _write_events(p, [{"kind": "episode", "episode": 1},
                      {"kind": "eval", "episode": 1}])
    recs, off = read_events(p, 0)
    assert [r["kind"] for r in recs] == ["episode", "eval"]
    # append more and continue from offset
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "episode", "episode": 2}) + "\n")
    recs2, off2 = read_events(p, off)
    assert len(recs2) == 1 and recs2[0]["episode"] == 2 and off2 > off


def test_read_events_ignores_partial_line(tmp_path):
    p = tmp_path / "events.jsonl"
    _write_events(p, [{"kind": "episode", "episode": 1}])
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"kind": "episode", "epi')   # partial write, no newline
    recs, off = read_events(p, 0)
    assert len(recs) == 1
    # completing the line later resumes cleanly
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('sode": 2}\n')
    recs2, _ = read_events(p, off)
    assert len(recs2) == 1 and recs2[0]["episode"] == 2


def test_latest_replays_and_list_runs(tmp_path):
    run = tmp_path / "runA"
    run.mkdir()
    _write_events(run / "events.jsonl",
                  [{"kind": "episode", "episode": 1},
                   {"kind": "replay", "tag": "best", "episode": 1, "events": []},
                   {"kind": "replay", "tag": "final", "episode": 2, "events": []}])
    runs = list_runs(tmp_path)
    assert [r["name"] for r in runs] == ["runA"]
    reps = latest_replays(run / "events.jsonl")
    assert [r["tag"] for r in reps] == ["best", "final"]


def test_api_events_elides_replays(tmp_path, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import viz.dashboard.server as srv
    run = tmp_path / "runA"
    run.mkdir()
    _write_events(run / "events.jsonl",
                  [{"kind": "episode", "episode": 1},
                   {"kind": "replay", "tag": "best", "episode": 1, "events": [],
                    "legs": {}, "bases": [], "airports": []}])
    monkeypatch.setattr(srv, "LOG_ROOT", tmp_path)
    client = TestClient(srv.app)
    r = client.get("/api/events", params={"run": "runA", "offset": 0}).json()
    assert len(r["records"]) == 1 and r["new_replays"] == 1
    reps = client.get("/api/replays", params={"run": "runA"}).json()
    assert reps[0]["tag"] == "best"
    assert client.get("/api/events", params={"run": "../evil"}).status_code == 404
