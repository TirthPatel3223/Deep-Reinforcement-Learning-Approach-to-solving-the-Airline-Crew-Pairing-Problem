"""Evaluate a trained policy on held-out instances and compare against the
GERAD prior-solution baselines (initialSolution.in).

Usage:
    python evaluate.py --checkpoint runs/<run>/best.pt [--instances instance1]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.loader import load_instance
from data.schemas import Instance, Pairing
from data.synth_perturb import PerturbConfig, make_splits, perturb
from env.crew_pairing_env import (N_GLOBAL_FEATURES, N_TOKEN_FEATURES,
                                  CrewPairingEnv)
from env.masking import ConstraintParams
from models.vit_dqn import ViTDQN
from utils import REPO, load_yaml, pick_device, pin_inference_determinism


def analyze_baseline(inst: Instance, params: ConstraintParams) -> dict:
    """Metrics of the prior pairing solution, measured with our classifiers.
    (The baseline may not satisfy our reconstructed duty rules; we report, not
    assert.) Credit = flight time + 1/2 deadhead time (GERAD spec §1)."""
    covered: set[str] = set()
    credit: dict[str, float] = {}
    short = critical = 0
    for p in inst.initial_solution:
        legs = [inst.legs[l] for l in p.leg_ids]
        for leg, dh in zip(legs, p.deadhead):
            credit[p.base] = credit.get(p.base, 0.0) + \
                (0.5 if dh else 1.0) * leg.flying_time / 60.0
            if not dh:
                covered.add(leg.leg_id)
        for a, b in zip(legs, legs[1:]):
            if b.dep_airport != a.arr_airport:
                continue
            buf = b.dep_time - a.arr_time
            if params.min_turn <= buf < params.min_sit:
                short += 1
            elif params.min_sit <= buf <= params.max_sit and \
                    buf - params.min_sit < 15:
                critical += 1
    return {
        "pairings": len(inst.initial_solution),
        "coverage": len(covered) / max(1, len(inst.legs)),
        "credit_hours": {b: round(v, 1) for b, v in sorted(credit.items())},
        "short_connections": short,
        "critical_connections": critical,
    }


def greedy_rollout(env: CrewPairingEnv, net: ViTDQN, device) -> dict:
    obs = env.reset()
    total = 0.0
    while True:
        if not obs["mask"].any():
            raise RuntimeError("no terminal info")
        tok = torch.from_numpy(obs["tokens"]).unsqueeze(0).to(device)
        mask = torch.from_numpy(obs["mask"]).unsqueeze(0).to(device)
        glob = torch.from_numpy(obs["global"]).unsqueeze(0).to(device)
        with torch.no_grad():
            a = int(net(tok, mask, glob).argmax(dim=1)[0])
        obs, r, done, info = env.step(a)
        total += r
        if done:
            s = info["episode"]
            s["reward_total"] = total
            return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--crew-class", choices=["cockpit", "cabin"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--beam", type=int, default=0,
                    help="beam width for Q-guided beam search (0 = greedy)")
    ap.add_argument("--branch", type=int, default=4,
                    help="actions expanded per beam")
    args = ap.parse_args()

    cfg = load_yaml("train.yaml")
    if args.instances:
        cfg["instances"] = args.instances
    if args.crew_class:
        cfg["crew_class"] = args.crew_class
    model_cfg = load_yaml("model.yaml")
    constraints = load_yaml("constraints.yaml")
    reward_cfg = load_yaml("reward.yaml")
    device = pick_device(cfg.get("device", "auto"))
    pin_inference_determinism()

    net = ViTDQN(N_TOKEN_FEATURES, N_GLOBAL_FEATURES, **model_cfg).to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
    net.load_state_dict(ck["policy"])
    net.eval()

    pcfg = PerturbConfig(**cfg["perturb"])
    report: dict = {"checkpoint": str(args.checkpoint), "crew_class": cfg["crew_class"],
                    "instances": {}}
    data_root = (REPO / cfg["data_root"]).resolve()
    for name in cfg["instances"]:
        base = load_instance(data_root / name / name)
        params = ConstraintParams.from_config(constraints, cfg["crew_class"])
        _, eval_seeds = make_splits(base, pcfg)
        rows = []
        for s in eval_seeds:
            inst = perturb(base, seed=s, cfg=pcfg)
            env = CrewPairingEnv(inst, constraints, reward_cfg,
                                 cfg["crew_class"], cfg["max_actions"])
            if args.beam > 0:
                from search import beam_search_rollout
                summary = beam_search_rollout(env, net, device,
                                              beam_width=args.beam,
                                              branch=args.branch)
                summary.pop("_env", None)
            else:
                summary = greedy_rollout(env, net, device)
            rows.append(summary)
            print(f"{inst.name}: coverage={summary['coverage']:.3f} "
                  f"reward={summary['reward_total']:.0f} "
                  f"pairings={summary['pairings']} stranded={summary['stranded']} "
                  f"short={summary['short_connections']}")
        agg = {k: float(np.mean([r[k] for r in rows]))
               for k in ("coverage", "reward_total", "pairings", "stranded",
                         "short_connections", "critical_connections", "nccs",
                         "deadheads")}
        baseline = analyze_baseline(base, params)
        report["instances"][name] = {"policy_heldout_mean": agg,
                                     "per_seed": rows, "baseline": baseline}
        print(f"[{name}] held-out mean coverage={agg['coverage']:.3f}  vs  "
              f"baseline(initialSolution) coverage={baseline['coverage']:.3f} "
              f"(short: {agg['short_connections']:.1f} vs {baseline['short_connections']})")

    out = args.out or args.checkpoint.parent / "evaluation.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
