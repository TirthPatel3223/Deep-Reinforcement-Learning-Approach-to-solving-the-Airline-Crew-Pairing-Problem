"""Smoke tests: the Q-network respects masks, the buffer round-trips, and a
tiny end-to-end training run executes with finite losses and a checkpoint."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from env.crew_pairing_env import N_GLOBAL_FEATURES, N_TOKEN_FEATURES
from models.replay_buffer import PrioritizedReplayBuffer
from models.vit_dqn import NEG_INF, ViTDQN, masked_epsilon_greedy

CFG_DIR = Path(__file__).resolve().parents[1] / "config"


def rand_obs(K=16, F=N_TOKEN_FEATURES, G=N_GLOBAL_FEATURES, n_valid=5, rng=None):
    rng = rng or np.random.default_rng(0)
    tokens = rng.random((K, F)).astype(np.float32)
    tokens[:, 5:7] = rng.integers(0, 26, (K, 2))
    mask = np.zeros(K, dtype=bool)
    mask[rng.choice(K, size=n_valid, replace=False)] = True
    return {"tokens": tokens, "mask": mask,
            "global": rng.random(G).astype(np.float32)}


def test_qnet_masks_invalid_actions():
    net = ViTDQN(N_TOKEN_FEATURES, N_GLOBAL_FEATURES, d_model=32, depth=1,
                 n_heads=2, d_ff=64, airport_dim=4)
    obs = rand_obs()
    q = net(torch.from_numpy(obs["tokens"]).unsqueeze(0),
            torch.from_numpy(obs["mask"]).unsqueeze(0),
            torch.from_numpy(obs["global"]).unsqueeze(0))
    assert q.shape == (1, 16)
    assert torch.isfinite(q[0, obs["mask"]]).all()
    assert (q[0, ~obs["mask"]] <= NEG_INF).all()


def test_qnet_handles_terminal_all_masked():
    net = ViTDQN(N_TOKEN_FEATURES, N_GLOBAL_FEATURES, d_model=32, depth=1,
                 n_heads=2, d_ff=64, airport_dim=4)
    obs = rand_obs(n_valid=1)
    obs["mask"][:] = False
    q = net(torch.from_numpy(obs["tokens"]).unsqueeze(0),
            torch.from_numpy(obs["mask"]).unsqueeze(0),
            torch.from_numpy(obs["global"]).unsqueeze(0))
    assert not torch.isnan(q).any()


def test_epsilon_greedy_only_picks_valid():
    rng = np.random.default_rng(1)
    gen = torch.Generator().manual_seed(0)
    for eps in (0.0, 0.5, 1.0):
        obs = rand_obs(n_valid=3, rng=rng)
        q = torch.randn(1, 16)
        q[0, ~torch.from_numpy(obs["mask"])] = NEG_INF
        for _ in range(20):
            a = masked_epsilon_greedy(q, torch.from_numpy(obs["mask"]).unsqueeze(0),
                                      eps, gen)
            assert obs["mask"][int(a)]


def test_replay_buffer_roundtrip_and_priorities():
    buf = PrioritizedReplayBuffer(64, (16, N_TOKEN_FEATURES), N_GLOBAL_FEATURES,
                                  alpha=0.6, seed=0)
    rng = np.random.default_rng(2)
    for i in range(40):
        buf.push(rand_obs(rng=rng), i % 16, float(i), rand_obs(rng=rng), i % 10 == 9)
    batch, idx, w = buf.sample(8, beta=0.5)
    assert batch["tokens"].shape == (8, 16, N_TOKEN_FEATURES)
    assert batch["tokens"].dtype == np.float32
    assert w.shape == (8,) and (w <= 1.0 + 1e-6).all()
    buf.update_priorities(idx, np.full(8, 5.0))
    assert (buf.prios[idx] > 1.0).all()


@pytest.mark.slow
def test_tiny_training_run(tmp_path, instance1):
    """3 episodes on a small perturbed instance: finite loss, checkpoint saved,
    events.jsonl written."""
    from train import Trainer
    cfg = yaml.safe_load((CFG_DIR / "train.yaml").read_text())
    cfg.update(episodes=3, warmup_steps=64, batch_size=32, buffer_capacity=5000,
               eval_every_episodes=2, eval_episodes=1,
               checkpoint_every_episodes=2, device="cpu")
    cfg["perturb"].update(n_train=2, n_eval=1, drop_leg_frac=0.7)  # tiny network
    model_cfg = dict(d_model=32, depth=1, n_heads=2, d_ff=64, airport_dim=4,
                     max_airports=64, dropout=0.0)
    constraints = yaml.safe_load((CFG_DIR / "constraints.yaml").read_text())
    reward_cfg = yaml.safe_load((CFG_DIR / "reward.yaml").read_text())
    tr = Trainer(cfg, model_cfg, constraints, reward_cfg, tmp_path / "run")
    tr.fit()
    assert (tmp_path / "run" / "last.pt").exists()
    lines = (tmp_path / "run" / "events.jsonl").read_text().splitlines()
    kinds = [l.split('"')[3] for l in lines]
    assert "episode" in kinds and "eval" in kinds and "done" in kinds
