"""Bake selected runs into the static demo site's data bundle.

The deployed site (`viz/site/`) has **no backend**: it never talks to a training
machine, never loads a checkpoint, and never runs a search. Everything it shows
is pre-recorded here — two solve recordings the visitor can play back step by
step, and the training runs behind the published numbers.

    python -m viz.build_site                 # rebuild viz/site/data/ in place
    python -m viz.build_site --out /tmp/site # write the bundle somewhere else

Add or swap a show by editing SHOWS below and re-running. The generated files
are committed so the site can be served by any static host with no build step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from viz.dashboard.replay import read_events

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
SITE = Path(__file__).resolve().parent / "site"

# Which recordings ship with the site. `run` names a directory under runs/.
# Order matters: the page opens on the first entry, so training leads.
SHOWS = [
    {
        "id": "train-cockpit",
        "kind": "training",
        "run": "multi-cockpit",
        "title": "Cockpit policy, 500 episodes",
        "blurb": "Training across 40 perturbed variants of instance1, evaluated "
                 "every 20 episodes on a disjoint held-out split.",
    },
    {
        "id": "train-cabin",
        "kind": "training",
        "run": "multi-cabin",
        "title": "Cabin policy, 500 episodes",
        "blurb": "The same architecture and schedule as the cockpit policy; only "
                 "the duty-limit block in constraints.yaml differs.",
    },
    {
        "id": "solve-cockpit-beam",
        "kind": "solve",
        "run": "solve-beam-cockpit-s9078",
        "title": "Cockpit crew, beam search",
        "blurb": "Beam search (width 8, branch 4) guided by the trained Q-network, "
                 "solving a schedule the policy has never seen.",
    },
    {
        "id": "solve-cabin-astar",
        "kind": "solve",
        "run": "solve-astar-cabin-s43667",
        "title": "Cabin crew, best-first search",
        "blurb": "Anytime best-first search (f = realized reward + max-Q), seeded "
                 "with a greedy dive so it can never do worse than greedy.",
    },
]

# Per-step counters the client actually renders (everything else is dropped).
STAT_KEYS = ("coverage", "pairings", "short_connections", "critical_connections",
             "nccs", "stranded", "deadheads", "credit_used")
EPISODE_KEYS = ("episode", "coverage", "reward_total", "loss", "eps")
MAX_TRAINING_REPLAYS = 2


def r(x, nd=3):
    """Round floats (and floats nested in dicts) to keep the bundle small."""
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [r(v, nd) for v in x]
    return x


def load(run: str) -> list[dict]:
    path = RUNS / run / "events.jsonl"
    if not path.exists():
        raise SystemExit(f"missing event log: {path}")
    records, _ = read_events(path, 0, limit=10_000_000)
    return records


def build_solve(show: dict) -> dict:
    """A recorded solve: the instance, every decision, and the running counters.

    `checkpoint` is deliberately dropped — it is a path on the training machine
    and has no meaning to a visitor.
    """
    start = end = None
    steps = []
    for rec in load(show["run"]):
        kind = rec.get("kind")
        if kind == "demo_start":
            start = rec
        elif kind == "demo_end":
            end = rec
        elif kind == "demo_step":
            # One env.step can emit several events; only the first carries the
            # decision and the counter snapshot. Keep them sparse and let the
            # client carry the last known values forward.
            stats = rec.get("stats") or {}
            step = {"step": rec["step"], "event": r(rec["event"]),
                    "coverage": r(rec.get("coverage"), 5)}
            if rec.get("considered"):
                step["considered"] = r(rec["considered"])
            if stats:
                step["stats"] = {k: r(stats[k]) for k in STAT_KEYS if k in stats}
            steps.append(step)
    if not (start and end and steps):
        raise SystemExit(f"{show['run']}: incomplete recording")

    credit_cap = end["summary"].get("credit_cap")
    return {
        "id": show["id"], "kind": "solve",
        "title": show["title"], "blurb": show["blurb"],
        "run": show["run"],
        "instance": start["instance"], "crew_class": start["crew_class"],
        "algo": start.get("algo") or "greedy", "seed": start["seed"],
        "n_legs": start["n_legs"],
        "legs": start["legs"], "bases": start["bases"], "airports": start["airports"],
        "credit_cap": r(credit_cap) if credit_cap else None,
        "steps": steps,
        "summary": r(end["summary"]),
        "wall_time": r(end.get("wall_time")),
    }


def build_training(show: dict) -> dict:
    """A training run: the metric timelines plus a couple of episode traces."""
    episodes, evals, replays, last = [], [], [], None
    for rec in load(show["run"]):
        kind = rec.get("kind")
        if kind == "episode":
            episodes.append({**{k: r(rec.get(k)) for k in EPISODE_KEYS},
                             "reward_terms": r(rec.get("reward_terms") or {})})
            last = rec
        elif kind == "eval":
            evals.append({"episode": rec["episode"], "coverage": r(rec["coverage"]),
                          "reward": r(rec.get("reward"))})
        elif kind == "replay":
            replays.append(rec)

    # keep the best-coverage trace and the last one (they are the interesting two)
    labels = {}
    if replays:
        best = max(replays, key=lambda x: (x.get("summary") or {}).get("coverage", 0))
        chosen = [best] if best is replays[-1] else [best, replays[-1]]
        replays = chosen[:MAX_TRAINING_REPLAYS]
        # "best" wins the label when the best trace is also the last one
        labels = {id(replays[-1]): "final episode", id(best): "best episode"}

    return {
        "id": show["id"], "kind": "training",
        "title": show["title"], "blurb": show["blurb"],
        "run": show["run"],
        "crew_class": (last or {}).get("crew_class"),
        "episodes": episodes, "evals": evals,
        "replays": [{"label": labels.get(id(x), "episode"), "episode": x.get("episode"),
                     "summary": r(x.get("summary") or {}), "events": r(x["events"]),
                     "legs": x["legs"], "bases": x["bases"], "airports": x["airports"]}
                    for x in replays],
        "credit_cap": r((last or {}).get("credit_cap")) if last else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SITE / "data")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    manifest = []
    for show in SHOWS:
        data = build_solve(show) if show["kind"] == "solve" else build_training(show)
        path = out / f"{show['id']}.json"
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        size = path.stat().st_size
        entry = {"id": show["id"], "kind": show["kind"], "title": show["title"],
                 "blurb": show["blurb"], "file": f"data/{show['id']}.json"}
        if show["kind"] == "solve":
            entry |= {"crew_class": data["crew_class"], "algo": data["algo"],
                      "instance": data["instance"], "steps": len(data["steps"]),
                      "coverage": data["summary"].get("coverage")}
        else:
            entry |= {"crew_class": data["crew_class"],
                      "episodes": len(data["episodes"]),
                      "traces": len(data["replays"])}
        manifest.append(entry)
        print(f"  {show['id']:24s} {size/1e6:5.2f} MB  <- runs/{show['run']}")

    (out / "manifest.json").write_text(
        json.dumps({"shows": manifest}, indent=1), encoding="utf-8")
    total = sum(p.stat().st_size for p in out.glob("*.json"))
    print(f"wrote {len(manifest)} shows to {out}  ({total/1e6:.2f} MB total)")


if __name__ == "__main__":
    main()
