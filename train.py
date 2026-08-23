"""Train one ViT-DQN policy per crew class across many perturbed instances.

Usage:
    python train.py                              # config/train.yaml defaults
    python train.py --episodes 100 --overfit    # single-instance overfit sanity
    python train.py --resume runs/<run>          # continue a run

Streams episode/eval events to runs/<run>/events.jsonl (live dashboard) and
scalars to TensorBoard under the same directory.
"""
from __future__ import annotations

import argparse
import copy
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as tnf

from data.loader import load_instance
from data.synth_perturb import PerturbConfig, make_splits, perturb
from env.crew_pairing_env import (N_GLOBAL_FEATURES, N_TOKEN_FEATURES,
                                  CrewPairingEnv)
from models.replay_buffer import PrioritizedReplayBuffer
from models.vit_dqn import ViTDQN, masked_epsilon_greedy
from utils import REPO, EventLog, load_yaml, pick_device, set_seeds


def obs_to_tensors(obs, device):
    return (torch.from_numpy(obs["tokens"]).unsqueeze(0).to(device),
            torch.from_numpy(obs["mask"]).unsqueeze(0).to(device),
            torch.from_numpy(obs["global"]).unsqueeze(0).to(device))


class Trainer:
    def __init__(self, cfg: dict, model_cfg: dict, constraints: dict,
                 reward_cfg: dict, run_dir: Path, overfit: bool = False):
        self.cfg = cfg
        self.overfit = overfit
        self.device = pick_device(cfg.get("device", "auto"))
        set_seeds(cfg["seed"])
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self.log = EventLog(run_dir / "events.jsonl")
        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(str(run_dir / "tb"))

        pcfg = PerturbConfig(**{k: v for k, v in cfg["perturb"].items()})
        self.envs_train: list[CrewPairingEnv] = []
        self.envs_eval: list[CrewPairingEnv] = []
        data_root = (REPO / cfg["data_root"]).resolve()
        for name in cfg["instances"]:
            base = load_instance(data_root / name / name)
            if overfit:
                inst = perturb(base, seed=0, cfg=pcfg)
                env = CrewPairingEnv(inst, constraints, reward_cfg,
                                     cfg["crew_class"], cfg["max_actions"])
                self.envs_train.append(env)
                self.envs_eval.append(env)
                continue
            tr, ev = make_splits(base, pcfg)
            for s in tr:
                inst = perturb(base, seed=s, cfg=pcfg)
                self.envs_train.append(CrewPairingEnv(
                    inst, constraints, reward_cfg, cfg["crew_class"], cfg["max_actions"]))
            for s in ev:
                inst = perturb(base, seed=s, cfg=pcfg)
                self.envs_eval.append(CrewPairingEnv(
                    inst, constraints, reward_cfg, cfg["crew_class"], cfg["max_actions"]))

        self.policy = ViTDQN(N_TOKEN_FEATURES, N_GLOBAL_FEATURES, **model_cfg).to(self.device)
        self.target = copy.deepcopy(self.policy).eval()
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=cfg["lr"])
        self.buffer = PrioritizedReplayBuffer(
            cfg["buffer_capacity"], (cfg["max_actions"], N_TOKEN_FEATURES),
            N_GLOBAL_FEATURES, alpha=cfg["prioritized_replay"]["alpha"],
            seed=cfg["seed"])
        self.rng = torch.Generator().manual_seed(cfg["seed"])
        self.np_rng = np.random.default_rng(cfg["seed"])
        self.env_step = 0
        self.episode = 0
        self.best_eval_coverage = -1.0
        self.amp = bool(cfg.get("mixed_precision")) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

    # -------------------------------------------------------------- schedule

    def epsilon(self) -> float:
        e = self.cfg["epsilon"]
        frac = min(1.0, self.env_step / e["decay_steps"])
        return e["start"] + (e["end"] - e["start"]) * frac

    def beta(self) -> float:
        p = self.cfg["prioritized_replay"]
        total = self.cfg["episodes"]
        frac = min(1.0, self.episode / max(1, total))
        return p["beta_start"] + (p["beta_end"] - p["beta_start"]) * frac

    # -------------------------------------------------------------- learning

    def select_action(self, obs, eps: float) -> int:
        tok, mask, glob = obs_to_tensors(obs, self.device)
        with torch.no_grad():
            q = self.policy(tok, mask, glob)
        return int(masked_epsilon_greedy(q.cpu(), mask.cpu(), eps, self.rng)[0])

    def train_step(self) -> float | None:
        if self.buffer.size < max(self.cfg["warmup_steps"], self.cfg["batch_size"]):
            return None
        batch, idx, weights = self.buffer.sample(self.cfg["batch_size"], self.beta())
        dev = self.device
        tok = torch.from_numpy(batch["tokens"]).to(dev)
        mask = torch.from_numpy(batch["mask"]).to(dev)
        glob = torch.from_numpy(batch["global"]).to(dev)
        act = torch.from_numpy(batch["action"]).to(dev)
        rew = torch.from_numpy(batch["reward"]).to(dev)
        ntok = torch.from_numpy(batch["next_tokens"]).to(dev)
        nmask = torch.from_numpy(batch["next_mask"]).to(dev)
        nglob = torch.from_numpy(batch["next_global"]).to(dev)
        done = torch.from_numpy(batch["done"]).to(dev)
        w = torch.from_numpy(weights).to(dev)

        with torch.amp.autocast("cuda", enabled=self.amp):
            q = self.policy(tok, mask, glob).gather(1, act.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                # Double DQN: online net picks a*, target net evaluates it
                nq_online = self.policy(ntok, nmask, nglob)
                a_star = nq_online.argmax(dim=1)
                nq_target = self.target(ntok, nmask, nglob)
                next_q = nq_target.gather(1, a_star.unsqueeze(1)).squeeze(1)
                has_next = nmask.any(dim=1).float()
                y = rew + self.cfg["gamma"] * (1 - done) * has_next * next_q
            td = q - y
            loss = (w * tnf.huber_loss(q, y, reduction="none")).mean()

        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg["grad_clip"])
        self.scaler.step(self.opt)
        self.scaler.update()
        self.buffer.update_priorities(idx, td.detach().cpu().numpy())
        return float(loss.item())

    # -------------------------------------------------------------- episodes

    def run_episode(self, env: CrewPairingEnv, eps: float, learn: bool = True):
        obs = env.reset()
        total, losses = 0.0, []
        while True:
            if not obs["mask"].any():
                break
            a = self.select_action(obs, eps)
            next_obs, r, done, info = env.step(a)
            if learn:
                self.buffer.push(obs, a, r, next_obs, done)
                self.env_step += 1
                if self.env_step % self.cfg["train_every"] == 0:
                    loss = self.train_step()
                    if loss is not None:
                        losses.append(loss)
                if self.env_step % self.cfg["target_update_every"] == 0:
                    self.target.load_state_dict(self.policy.state_dict())
            total += r
            obs = next_obs
            if done:
                return info["episode"], total, losses
        raise RuntimeError("episode ended without terminal")

    def evaluate(self) -> dict:
        envs = self.envs_eval
        if not self.overfit:
            k = min(self.cfg["eval_episodes"], len(envs))
            envs = list(self.np_rng.choice(envs, size=k, replace=False))
        summaries = []
        for env in envs:
            s, total, _ = self.run_episode(env, eps=0.0, learn=False)
            s["reward_total"] = total
            summaries.append(s)
        agg = {
            "coverage": float(np.mean([s["coverage"] for s in summaries])),
            "reward": float(np.mean([s["reward_total"] for s in summaries])),
            "stranded": float(np.mean([s["stranded"] for s in summaries])),
            "short": float(np.mean([s["short_connections"] for s in summaries])),
            "critical": float(np.mean([s["critical_connections"] for s in summaries])),
            "nccs": float(np.mean([s["nccs"] for s in summaries])),
            "pairings": float(np.mean([s["pairings"] for s in summaries])),
            "deadheads": float(np.mean([s["deadheads"] for s in summaries])),
        }
        return agg

    # ------------------------------------------------------------------ main

    def save_checkpoint(self, name: str = "last.pt") -> None:
        torch.save({
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "opt": self.opt.state_dict(),
            "env_step": self.env_step,
            "episode": self.episode,
            "best_eval_coverage": self.best_eval_coverage,
        }, self.run_dir / name)

    def load_checkpoint(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ck["policy"])
        self.target.load_state_dict(ck["target"])
        self.opt.load_state_dict(ck["opt"])
        self.env_step = ck["env_step"]
        self.episode = ck["episode"]
        self.best_eval_coverage = ck.get("best_eval_coverage", -1.0)

    def fit(self) -> None:
        cfg = self.cfg
        t0 = time.time()
        while self.episode < cfg["episodes"]:
            self.episode += 1
            env = self.envs_train[int(self.np_rng.integers(len(self.envs_train)))]
            eps = self.epsilon()
            summary, _, losses = self.run_episode(env, eps)
            mean_loss = float(np.mean(losses)) if losses else None

            self.log.emit("episode", episode=self.episode, eps=eps,
                          loss=mean_loss, env_step=self.env_step, **summary)
            self.tb.add_scalar("train/coverage", summary["coverage"], self.episode)
            self.tb.add_scalar("train/reward", summary["reward_total"], self.episode)
            self.tb.add_scalar("train/stranded", summary["stranded"], self.episode)
            self.tb.add_scalar("train/short_conns", summary["short_connections"], self.episode)
            self.tb.add_scalar("train/epsilon", eps, self.episode)
            for term, v in summary["reward_terms"].items():
                self.tb.add_scalar(f"reward_terms/{term}", v, self.episode)
            if mean_loss is not None:
                self.tb.add_scalar("train/loss", mean_loss, self.episode)

            if self.episode % cfg["eval_every_episodes"] == 0:
                agg = self.evaluate()
                self.log.emit("eval", episode=self.episode, **agg)
                for k, v in agg.items():
                    self.tb.add_scalar(f"eval/{k}", v, self.episode)
                self.tb.add_scalar("generalization/coverage_gap",
                                   summary["coverage"] - agg["coverage"], self.episode)
                self._dump_replay(tag=f"ep{self.episode}")
                if agg["coverage"] > self.best_eval_coverage:
                    self.best_eval_coverage = agg["coverage"]
                    self.save_checkpoint("best.pt")
                    self._dump_replay(tag="best")
            if self.episode % cfg["checkpoint_every_episodes"] == 0:
                self.save_checkpoint("last.pt")
        self.save_checkpoint("last.pt")
        self._dump_replay(tag="final")
        self.log.emit("done", episodes=self.episode,
                      wall_time=time.time() - t0,
                      best_eval_coverage=self.best_eval_coverage)
        self.log.close()
        self.tb.close()

    def _dump_replay(self, tag: str) -> None:
        """Greedy rollout on the first eval env, full event trace for the
        dashboard's replay mode."""
        env = self.envs_eval[0]
        summary, _, _ = self.run_episode(env, eps=0.0, learn=False)
        legs = {lid: {"dep": l.dep_airport, "arr": l.arr_airport,
                      "dep_t": l.dep_time, "arr_t": l.arr_time}
                for lid, l in env.inst.legs.items()}
        self.log.emit("replay", tag=tag, episode=self.episode, summary=summary,
                      events=env.events, legs=legs,
                      bases=env.bases, airports=sorted(env.inst.airports))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--crew-class", choices=["cockpit", "cabin"])
    ap.add_argument("--run-name")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--overfit", action="store_true",
                    help="train and eval on the single pristine instance (sanity)")
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config).name)
    if args.episodes:
        cfg["episodes"] = args.episodes
    if args.instances:
        cfg["instances"] = args.instances
    if args.crew_class:
        cfg["crew_class"] = args.crew_class

    model_cfg = load_yaml("model.yaml")
    constraints = load_yaml("constraints.yaml")
    reward_cfg = load_yaml("reward.yaml")

    run_name = args.run_name or cfg.get("run_name") or \
        time.strftime("%Y%m%d-%H%M%S") + f"-{cfg['crew_class']}"
    run_dir = args.resume or (REPO / cfg["log_dir"] / run_name)

    trainer = Trainer(cfg, model_cfg, constraints, reward_cfg, run_dir,
                      overfit=args.overfit)
    if args.resume and (run_dir / "last.pt").exists():
        trainer.load_checkpoint(run_dir / "last.pt")
        print(f"resumed at episode {trainer.episode}, env_step {trainer.env_step}")
    else:
        snap = run_dir / "config"
        snap.mkdir(parents=True, exist_ok=True)
        # train.yaml is written as the EFFECTIVE config (CLI overrides applied),
        # not a raw file copy — downstream tools (dashboard checkpoint lookup)
        # rely on the snapshot's crew_class being what the run actually used
        import yaml as _yaml
        (snap / "train.yaml").write_text(_yaml.safe_dump(cfg, sort_keys=False))
        for f in ("model.yaml", "constraints.yaml", "reward.yaml"):
            shutil.copy(REPO / "config" / f, snap / f)

    print(f"device={trainer.device}  train_envs={len(trainer.envs_train)}  "
          f"eval_envs={len(trainer.envs_eval)}  run={run_dir}")
    trainer.fit()


if __name__ == "__main__":
    main()
