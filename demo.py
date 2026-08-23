"""Watch a trained policy construct pairings LIVE on the dashboard.

Generates a fresh instance (unseen seed => new schedule jitter, new
availability/credit tables, new vacations and leg preferences from the GERAD
generators), then streams every decision — with the Q-values of the top
alternatives the agent considered — to runs/<name>/events.jsonl. Open the
dashboard (python -m viz.dashboard.server), select the demo run, and watch in
Live mode; the finished episode is also registered for Replay-mode scrubbing.

    python demo.py --checkpoint runs/multi-cockpit/best.pt --seed 101
    python demo.py --checkpoint runs/multi-cabin/best.pt --crew-class cabin \
                   --seed 202 --delay 0.15
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from data.loader import load_instance
from data.synth_perturb import PerturbConfig, perturb
from env.crew_pairing_env import (N_GLOBAL_FEATURES, N_TOKEN_FEATURES,
                                  CrewPairingEnv)
from env.masking import ConnType
from models.vit_dqn import ViTDQN
from utils import REPO, EventLog, load_yaml, pick_device, pin_inference_determinism

CONN_NAME = {int(ConnType.SHORT): "short", int(ConnType.SIT): "sit",
             int(ConnType.LAYOVER): "layover"}


def describe_action(env: CrewPairingEnv, idx: int) -> dict:
    if idx == 0:
        return {"action": "CLOSE", "leg": None, "conn": None}
    leg, ct, dh = env._cands[idx - 1]
    kind = "start" if env.ps is None else CONN_NAME.get(int(ct), "sit")
    action = "DEADHEAD" if dh else ("APPEND" if env.ps is not None else "START")
    return {"action": action, "leg": leg.leg_id, "conn": kind,
            "route": f"{leg.dep_airport}->{leg.arr_airport}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--instance", default="instance1")
    ap.add_argument("--crew-class", choices=["cockpit", "cabin"], default="cockpit")
    ap.add_argument("--seed", type=int, default=101,
                    help="perturbation seed; anything >48 was never seen in training")
    ap.add_argument("--delay", type=float, default=0.2, help="seconds per decision")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="exploration for the demo (0 = pure greedy)")
    ap.add_argument("--top-k", type=int, default=3, help="alternatives to stream")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--search", choices=["greedy", "beam", "astar"],
                    default="greedy",
                    help="greedy = live argmax-Q decisions; beam / astar = "
                         "solve first with search, then stream the winning "
                         "plan (see search.py for the A* admissibility caveat)")
    args = ap.parse_args()

    cfg = load_yaml("train.yaml")
    model_cfg = load_yaml("model.yaml")
    constraints = load_yaml("constraints.yaml")
    reward_cfg = load_yaml("reward.yaml")
    device = pick_device(cfg.get("device", "auto"))
    pin_inference_determinism()
    rng = np.random.default_rng(args.seed)

    base = load_instance((REPO / cfg["data_root"]).resolve() / args.instance / args.instance)
    inst = perturb(base, seed=args.seed, cfg=PerturbConfig(**cfg["perturb"]))
    env = CrewPairingEnv(inst, constraints, reward_cfg, args.crew_class,
                         cfg["max_actions"])

    net = ViTDQN(N_TOKEN_FEATURES, N_GLOBAL_FEATURES, **model_cfg).to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
    net.load_state_dict(ck["policy"])
    net.eval()

    name = args.run_name or f"demo-{args.search}-{args.crew_class}-s{args.seed}"
    log = EventLog(REPO / cfg["log_dir"] / name / "events.jsonl")
    legs_meta = {lid: {"dep": l.dep_airport, "arr": l.arr_airport,
                       "dep_t": l.dep_time, "arr_t": l.arr_time}
                 for lid, l in inst.legs.items()}
    log.emit("demo_start", name=name, instance=inst.name,
             crew_class=args.crew_class, seed=args.seed, algo=args.search,
             checkpoint=str(args.checkpoint), legs=legs_meta,
             bases=env.bases, airports=sorted(inst.airports),
             n_legs=len(inst.legs))
    print(f"streaming to runs/{name}/events.jsonl — select run '{name}' in the "
          f"dashboard (Live mode). {len(inst.legs)} legs, seed {args.seed}, "
          f"algo {args.search}.")

    t0 = time.time()
    plan = None
    if args.search != "greedy":
        # solve first on a separate env, then stream the winning plan below
        from search import astar_rollout, beam_search_rollout
        search_env = CrewPairingEnv(inst, constraints, reward_cfg,
                                    args.crew_class, cfg["max_actions"])
        if args.search == "beam":
            result = beam_search_rollout(search_env, net, device,
                                         beam_width=8, branch=4)
        else:
            result = astar_rollout(search_env, net, device)
        plan = list(result["_actions"])
        print(f"{args.search} search done in {time.time()-t0:.1f}s "
              f"(coverage {result['coverage']:.3f}); streaming the plan…")

    obs = env.reset()
    step = 0
    plan_i = 0
    while obs["mask"].any():
        tok = torch.from_numpy(obs["tokens"]).unsqueeze(0).to(device)
        mask = torch.from_numpy(obs["mask"]).unsqueeze(0).to(device)
        glob = torch.from_numpy(obs["global"]).unsqueeze(0).to(device)
        with torch.no_grad():
            q = net(tok, mask, glob)[0].cpu().numpy()
        valid = np.flatnonzero(obs["mask"])
        if plan is not None:
            a = plan[plan_i]
            plan_i += 1
            assert obs["mask"][a], "search plan diverged from env state"
        elif args.epsilon > 0 and rng.random() < args.epsilon:
            a = int(rng.choice(valid))
        else:
            a = int(valid[np.argmax(q[valid])])
        order = valid[np.argsort(q[valid])[::-1]][:args.top_k]
        considered = [{**describe_action(env, int(i)), "q": round(float(q[i]), 3),
                       "chosen": int(i) == a} for i in order]

        n_before = len(env.events)
        obs, r, done, info = env.step(a)
        step += 1
        # running snapshot (post-step) so the dashboard's "Latest Episode"
        # panel updates live as the instance is solved, not just at the end
        snap = env._episode_summary()
        for j, ev in enumerate(env.events[n_before:]):
            log.emit("demo_step", step=step, event=ev,
                     considered=considered if j == 0 else None,
                     coverage=env.stats.covered / max(1, len(inst.legs)),
                     reward=r if j == 0 else None,
                     stats=snap if j == 0 else None)
        if args.delay:
            time.sleep(args.delay)
        if done:
            summary = info["episode"]
            log.emit("replay", tag=f"demo-{args.search}-s{args.seed}",
                     episode=args.seed,
                     summary=summary, events=env.events, legs=legs_meta,
                     bases=env.bases, airports=sorted(inst.airports))
            log.emit("demo_end", summary=summary, wall_time=time.time() - t0)
            log.close()
            print(f"done in {time.time()-t0:.0f}s: coverage "
                  f"{summary['coverage']:.3f}, {summary['pairings']} pairings, "
                  f"{summary['stranded']} stranded, "
                  f"{summary['short_connections']} short connections")
            return
    raise RuntimeError("episode ended without terminal")


if __name__ == "__main__":
    main()
