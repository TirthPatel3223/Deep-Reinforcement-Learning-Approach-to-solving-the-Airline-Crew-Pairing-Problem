"""Shared helpers: config loading, seeding, device selection, JSONL event log."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent


def load_yaml(name: str) -> dict:
    return yaml.safe_load((REPO / "config" / name).read_text())


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pin_inference_determinism() -> None:
    """Pin the attention-kernel backend and disable nondeterministic algorithm
    selection. Without this, identical inputs on CUDA can produce different
    greedy rollouts ACROSS process launches (deterministic within one process,
    not across them) — PyTorch's SDPA backend selection introduces tiny
    floating-point differences that flip Q-value tie-breaks and cascade into
    entirely different trajectories (assumption A-M4). Call this before any
    diagnostic or comparison that loads a frozen checkpoint and expects
    reproducible rollouts (evaluate.py, demo.py, search.py callers)."""
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("device: cuda requested but not available")
        return torch.device("cuda")
    return torch.device("cpu")


class EventLog:
    """Append-only JSONL stream consumed by the live dashboard (viz/)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8", buffering=1)  # line-buffered

    def emit(self, kind: str, **payload) -> None:
        rec = {"kind": kind, "t": time.time(), **payload}
        self._fh.write(json.dumps(rec, default=float) + "\n")

    def close(self) -> None:
        self._fh.close()
