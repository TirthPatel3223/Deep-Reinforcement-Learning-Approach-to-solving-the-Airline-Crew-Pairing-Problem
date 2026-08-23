"""Live training dashboard server.

    python -m viz.dashboard.server [--log-dir runs] [--port 8000]

The trainer is fully decoupled: it appends JSONL events to
runs/<run>/events.jsonl; this server tails the file on demand and the browser
client polls /api/events, so training never blocks on rendering.
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .replay import latest_replays, list_runs, read_events

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

app = FastAPI(title="crew_rl dashboard")
LOG_ROOT = REPO / "runs"


@app.get("/api/runs")
def api_runs():
    return list_runs(LOG_ROOT)


def _events_path(run: str) -> Path:
    p = (LOG_ROOT / run / "events.jsonl").resolve()
    if not str(p).startswith(str(LOG_ROOT.resolve())) or not p.exists():
        raise HTTPException(404, f"unknown run {run!r}")
    return p


@app.get("/api/events")
def api_events(run: str, offset: int = 0):
    """Tail the run's event log from byte `offset`. Replay records are elided
    here (fetch via /api/replays) to keep the polling payload small."""
    records, new_offset = read_events(_events_path(run), offset)
    slim = [r for r in records if r.get("kind") != "replay"]
    n_replays = sum(1 for r in records if r.get("kind") == "replay")
    return JSONResponse({"records": slim, "offset": new_offset,
                         "new_replays": n_replays})


@app.get("/api/replays")
def api_replays(run: str):
    return latest_replays(_events_path(run))


def _run_crew_class(d: Path) -> str | None:
    """The crew class a run actually trained: read it from the run's own
    episode events (authoritative — includes CLI overrides), falling back to
    the config snapshot."""
    ev = d / "events.jsonl"
    if ev.exists():
        records, _ = read_events(ev, 0, limit=5)
        for r in records:
            cls = r.get("crew_class")
            if cls:
                return cls
    cfg = d / "config" / "train.yaml"
    if cfg.exists():
        try:
            return yaml.safe_load(cfg.read_text()).get("crew_class")
        except Exception:
            pass
    return None


def _find_checkpoint(crew_class: str) -> Path | None:
    """Newest best.pt whose run was trained for `crew_class` (falls back to
    the newest best.pt of any class)."""
    candidates = []
    for d in LOG_ROOT.iterdir() if LOG_ROOT.exists() else []:
        ck = d / "best.pt"
        if not ck.exists():
            continue
        candidates.append((ck.stat().st_mtime, _run_crew_class(d), ck))
    matching = [c for c in candidates if c[1] == crew_class]
    pool = matching or candidates
    return max(pool)[2] if pool else None


@app.post("/api/solve")
def api_solve(crew_class: str = "cockpit", algo: str = "astar",
              seed: int | None = None, delay: float = 0.15):
    """Generate a fresh (unseen) instance and solve it with the requested
    algorithm, streaming to a new run the dashboard can follow live."""
    if algo not in ("greedy", "beam", "astar"):
        raise HTTPException(400, f"unknown algo {algo!r}")
    if crew_class not in ("cockpit", "cabin"):
        raise HTTPException(400, f"unknown crew_class {crew_class!r}")
    ckpt = _find_checkpoint(crew_class)
    if ckpt is None:
        raise HTTPException(409, "no trained checkpoint (best.pt) found in any run")
    seed = seed if seed is not None else random.randint(100, 99999)
    run_name = f"solve-{algo}-{crew_class}-s{seed}"
    subprocess.Popen(
        [sys.executable, "demo.py", "--checkpoint", str(ckpt),
         "--crew-class", crew_class, "--seed", str(seed),
         "--search", algo, "--delay", str(delay), "--run-name", run_name],
        cwd=str(REPO))
    return {"run": run_name, "seed": seed, "algo": algo,
            "checkpoint": str(ckpt)}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=str(REPO / "runs"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    global LOG_ROOT
    LOG_ROOT = Path(args.log_dir).resolve()
    print(f"dashboard: http://{args.host}:{args.port}  (log root: {LOG_ROOT})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
