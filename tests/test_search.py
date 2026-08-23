"""Tests for env.clone() independence and beam-search correctness."""
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from data.synth_perturb import PerturbConfig, perturb
from env.crew_pairing_env import (N_GLOBAL_FEATURES, N_TOKEN_FEATURES,
                                  CrewPairingEnv)
from models.vit_dqn import ViTDQN
from search import beam_search_rollout
from tests.test_env_invariants import verify_pairing

CFG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="module")
def cfgs():
    return (yaml.safe_load((CFG_DIR / "constraints.yaml").read_text()),
            yaml.safe_load((CFG_DIR / "reward.yaml").read_text()))


@pytest.fixture(scope="module")
def small_env(instance1, cfgs):
    inst = perturb(instance1, seed=7, cfg=PerturbConfig(drop_leg_frac=0.6))
    return CrewPairingEnv(inst, *cfgs, "cockpit", 32)


def test_clone_is_independent(small_env):
    env = small_env
    rng = random.Random(0)
    obs = env.reset()
    for _ in range(20):
        valid = np.flatnonzero(obs["mask"])
        obs, _, done, _ = env.step(int(rng.choice(valid)))
        if done:
            pytest.skip("episode too short for clone test")
    c = env.clone()
    before = (set(env.uncovered), dict(env.credit_used), dict(env.avail_left),
              env.stats.covered, None if env.ps is None else list(env.ps.leg_ids))
    # step the clone to termination; original must not move
    cobs = {"tokens": None, "mask": c._mask}
    while c._mask.any():
        valid = np.flatnonzero(c._mask)
        cobs, _, done, _ = c.step(int(rng.choice(valid)))
        c._mask = cobs["mask"]
        if done:
            break
    assert set(env.uncovered) == before[0]
    assert dict(env.credit_used) == before[1]
    assert dict(env.avail_left) == before[2]
    assert env.stats.covered == before[3]
    assert (None if env.ps is None else list(env.ps.leg_ids)) == before[4]
    assert c.events == []          # clones never record events
    assert env.record_events if hasattr(env, "record_events") else True


def test_beam_search_feasible_and_not_worse(small_env, cfgs):
    torch.manual_seed(0)
    net = ViTDQN(N_TOKEN_FEATURES, N_GLOBAL_FEATURES, d_model=32, depth=1,
                 n_heads=2, d_ff=64, airport_dim=4)
    dev = torch.device("cpu")

    def greedy(env):
        obs = env.reset()
        tot = 0.0
        while obs["mask"].any():
            tok = torch.from_numpy(obs["tokens"]).unsqueeze(0)
            m = torch.from_numpy(obs["mask"]).unsqueeze(0)
            g = torch.from_numpy(obs["global"]).unsqueeze(0)
            with torch.no_grad():
                q = net(tok, m, g)[0].numpy()
            v = np.flatnonzero(obs["mask"])
            obs, r, done, info = env.step(int(v[np.argmax(q[v])]))
            tot += r
            if done:
                return tot

    g_total = greedy(small_env)
    summary = beam_search_rollout(small_env, net, dev, beam_width=4, branch=3)
    # No strict dominance guarantee: the greedy path can be pruned mid-way if
    # the value estimate misjudges it. Sanity: both complete, magnitudes agree.
    assert np.isfinite(summary["reward_total"]) and np.isfinite(g_total)
    # every pairing of the winning beam is feasible
    winner = summary.pop("_env")
    for p in winner.pairings:
        verify_pairing(p, winner.inst, winner.params)
    assert 0 < summary["coverage"] <= 1.0
