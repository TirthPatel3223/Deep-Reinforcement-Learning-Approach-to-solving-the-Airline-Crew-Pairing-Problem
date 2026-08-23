"""Headless export of episode replays for the paper: PNG snapshot + GIF/MP4.

    python -m viz.dashboard.export --run runs/<run> [--tag best] [--gif] [--mp4]

Uses the same circular layout as the web client. GIF via Pillow (always
available); MP4 via ffmpeg if installed.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter

from .replay import latest_replays

# palette (light mode; matches viz/dashboard/static/style.css)
COL = {"start": "#2a78d6", "sit": "#2a78d6", "short": "#1baf7a",
       "layover": "#4a3aa7", "critical": "#ec835a", "ncc": "#d03b3b",
       "strand": "#d03b3b", "deadhead": "#898781", "base": "#2a78d6",
       "airport": "#898781", "crew": "#eda100", "ink": "#0b0b0b",
       "surface": "#fcfcfb"}
CONN = {1: "short", 2: "sit", 3: "layover"}


def layout(replay: dict) -> dict[str, tuple[float, float]]:
    bases = set(replay["bases"])
    outs = [a for a in replay["airports"] if a not in bases]
    pos = {}
    for i, a in enumerate(outs):
        th = 2 * math.pi * i / max(1, len(outs)) - math.pi / 2
        pos[a] = (math.cos(th), math.sin(th))
    for i, b in enumerate(replay["bases"]):
        th = 2 * math.pi * i / len(replay["bases"]) - math.pi / 2
        pos[b] = (0.35 * math.cos(th), 0.35 * math.sin(th))
    return pos


def edges_up_to(replay: dict, cursor: int):
    edges, by_pairing, crew_at = [], {}, None
    for ev in replay["events"][:cursor]:
        if ev["type"] in ("start", "append"):
            leg = replay["legs"].get(ev.get("leg"))
            if not leg:
                continue
            kind = "start" if ev["type"] == "start" else CONN.get(ev.get("conn"), "sit")
            if ev.get("dh"):
                kind = "deadhead"
            elif ev["type"] == "append" and ev.get("reward", {}).get("robustness", 0) < 0:
                kind = "critical"
            e = {"from": leg["dep"], "to": leg["arr"], "kind": kind,
                 "pairing": ev.get("pairing")}
            edges.append(e)
            by_pairing.setdefault(e["pairing"], []).append(e)
            crew_at = leg["arr"]
        elif ev["type"] == "strand":
            for e in by_pairing.get(ev.get("pairing"), []):
                e["kind"] = "strand"
            crew_at = None
        elif ev["type"] == "close":
            crew_at = None
    return edges, crew_at


def draw_frame(ax, replay: dict, pos: dict, cursor: int) -> None:
    ax.clear()
    ax.set_facecolor(COL["surface"])
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    edges, crew_at = edges_up_to(replay, cursor)
    for e in edges:
        x1, y1 = pos[e["from"]]
        x2, y2 = pos[e["to"]]
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(
            arrowstyle="-", color=COL[e["kind"]], alpha=0.45, lw=1.2,
            linestyle="--" if e["kind"] == "layover" else
                      ":" if e["kind"] == "deadhead" else "-",
            connectionstyle="arc3,rad=0.12"))
    bases = set(replay["bases"])
    for a, (x, y) in pos.items():
        if a in bases:
            ax.scatter([x], [y], marker="s", s=90, c=COL["base"], zorder=3,
                       edgecolors=COL["surface"], linewidths=1.5)
            ax.annotate(a, (x, y), (0, 9), textcoords="offset points",
                        ha="center", fontsize=7, color=COL["ink"], weight="bold")
        else:
            ax.scatter([x], [y], s=14, c=COL["airport"], zorder=3)
            ax.annotate(a, (x, y), (0, 6), textcoords="offset points",
                        ha="center", fontsize=5.5, color=COL["airport"])
    if crew_at:
        x, y = pos[crew_at]
        ax.scatter([x], [y], s=140, c=COL["crew"], zorder=4,
                   edgecolors=COL["surface"], linewidths=2)
    sm = replay.get("summary", {})
    ax.set_title(
        f"{sm.get('instance','')} · {sm.get('crew_class','')} · ep{replay.get('episode')} "
        f"· step {cursor}/{len(replay['events'])} · coverage {100*sm.get('coverage',0):.1f}%",
        fontsize=9, color=COL["ink"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tag", default=None, help="replay tag (default: last)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--mp4", action="store_true")
    ap.add_argument("--stride", type=int, default=5, help="events per frame")
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    replays = latest_replays(args.run / "events.jsonl")
    if not replays:
        raise SystemExit("no replay records in this run yet")
    replay = next((r for r in reversed(replays) if r.get("tag") == args.tag),
                  replays[-1]) if args.tag else replays[-1]
    out = args.out or args.run / "export"
    out.mkdir(parents=True, exist_ok=True)
    tag = replay.get("tag", "replay")
    pos = layout(replay)
    fig, ax = plt.subplots(figsize=(7, 7), dpi=140)
    fig.patch.set_facecolor(COL["surface"])

    draw_frame(ax, replay, pos, len(replay["events"]))
    png = out / f"{tag}_final.png"
    fig.savefig(png, bbox_inches="tight", facecolor=COL["surface"])
    print(f"wrote {png}")

    if args.gif or args.mp4:
        frames = list(range(0, len(replay["events"]) + 1, args.stride))
        writers = []
        if args.gif:
            writers.append((PillowWriter(fps=args.fps), out / f"{tag}.gif"))
        if args.mp4:
            writers.append((FFMpegWriter(fps=args.fps), out / f"{tag}.mp4"))
        for writer, path in writers:
            try:
                with writer.saving(fig, str(path), dpi=100):
                    for c in frames:
                        draw_frame(ax, replay, pos, c)
                        writer.grab_frame()
                print(f"wrote {path}")
            except FileNotFoundError as e:
                print(f"skip {path.suffix}: {e}")
    plt.close(fig)


if __name__ == "__main__":
    main()
