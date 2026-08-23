"""Prioritized experience replay (proportional variant, numpy-based).

Stores fixed-shape transitions (tokens are float16 to halve memory; see
config/train.yaml buffer_capacity). Sampling probability p_i ∝ prio_i^alpha;
importance weights w_i = (N p_i)^-beta, max-normalized. beta anneals in the
trainer.
"""
from __future__ import annotations

import numpy as np


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, token_shape: tuple[int, int],
                 n_global: int, alpha: float = 0.6, seed: int = 0):
        self.capacity = capacity
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        K, F = token_shape
        self.tokens = np.zeros((capacity, K, F), dtype=np.float16)
        self.masks = np.zeros((capacity, K), dtype=bool)
        self.globals_ = np.zeros((capacity, n_global), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_tokens = np.zeros((capacity, K, F), dtype=np.float16)
        self.next_masks = np.zeros((capacity, K), dtype=bool)
        self.next_globals = np.zeros((capacity, n_global), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.prios = np.zeros(capacity, dtype=np.float64)
        self.pos = 0
        self.size = 0

    def push(self, obs, action, reward, next_obs, done) -> None:
        i = self.pos
        self.tokens[i] = obs["tokens"]
        self.masks[i] = obs["mask"]
        self.globals_[i] = obs["global"]
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_tokens[i] = next_obs["tokens"]
        self.next_masks[i] = next_obs["mask"]
        self.next_globals[i] = next_obs["global"]
        self.dones[i] = float(done)
        self.prios[i] = self.prios[:self.size].max() if self.size else 1.0
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float):
        p = self.prios[:self.size] ** self.alpha
        p = p / p.sum()
        idx = self.rng.choice(self.size, size=batch_size, p=p, replace=True)
        weights = (self.size * p[idx]) ** (-beta)
        weights = weights / weights.max()
        batch = {
            "tokens": self.tokens[idx].astype(np.float32),
            "mask": self.masks[idx],
            "global": self.globals_[idx],
            "action": self.actions[idx],
            "reward": self.rewards[idx],
            "next_tokens": self.next_tokens[idx].astype(np.float32),
            "next_mask": self.next_masks[idx],
            "next_global": self.next_globals[idx],
            "done": self.dones[idx],
        }
        return batch, idx, weights.astype(np.float32)

    def update_priorities(self, idx: np.ndarray, td_errors: np.ndarray) -> None:
        self.prios[idx] = np.abs(td_errors) + 1e-4
