"""Q-guided search over pairing construction: beam search and A*-style
best-first search, both using the value network as the heuristic.

Greedy decoding takes argmax-Q at each step. The two search modes:

- **Beam search** (`beam_search_rollout`): keeps the `beam_width` best partial
  solutions, expanding the top `branch` Q-ranked actions of each, scoring
  frontiers by  score = (cumulative reward so far) + max_a Q(s', a)  —
  realized return plus the network's estimate of the remaining return. All
  frontier evaluations at one depth are batched into a single forward.

- **A*-style best-first** (`astar_rollout`): a priority queue ordered by
  f(n) = g(n) + h(n) with g = realized reward and h = max_a Q(n, a). Unlike
  beam search (which advances a fixed-width frontier in lockstep), A* always
  expands the globally most promising node, so it can back-track to an
  earlier branch point when a line of construction turns sour.

**Honesty note on "A*":** classical A* guarantees optimality only with an
*admissible* (never-underestimating) heuristic. The only sound bound here is
"every remaining leg gets covered with no penalties", which is so loose that
true A* degenerates into breadth-first search over an astronomically large
state graph with no reusable closed set (states are effectively unique). The
learned h is far better informed but NOT admissible, so this is *anytime
best-first search with a learned heuristic* — the A* algorithmic skeleton
without the optimality certificate. It returns the best completed trajectory
found within `node_budget` expansions.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import torch

from env.crew_pairing_env import CrewPairingEnv


@dataclass(order=True)
class Beam:
    score: float
    cum_reward: float = field(compare=False)
    env: CrewPairingEnv = field(compare=False)
    obs: dict | None = field(compare=False)
    done: bool = field(compare=False)
    info: dict | None = field(compare=False, default=None)
    actions: tuple[int, ...] = field(compare=False, default=())


def _batched_q(net, device, obs_list: list[dict]) -> list[np.ndarray]:
    tok = torch.from_numpy(np.stack([o["tokens"] for o in obs_list])).to(device)
    mask = torch.from_numpy(np.stack([o["mask"] for o in obs_list])).to(device)
    glob = torch.from_numpy(np.stack([o["global"] for o in obs_list])).to(device)
    with torch.no_grad():
        q = net(tok, mask, glob).cpu().numpy()
    return [q[i] for i in range(len(obs_list))]


def beam_search_rollout(env: CrewPairingEnv, net, device,
                        beam_width: int = 8, branch: int = 4,
                        max_steps: int | None = None) -> dict:
    """Run one episode with value-guided beam search. Returns the episode
    summary of the best finished beam (by realized cumulative reward). The
    passed env is left on the winning trajectory's final state only in the
    sense that the returned summary/pairings come from the winning clone —
    read results from the return value, not from `env`."""
    net.eval()
    obs = env.reset()
    root = env.clone()
    root_obs = {k: v.copy() for k, v in obs.items()}
    beams = [Beam(0.0, 0.0, root, root_obs, done=False)]
    finished: list[Beam] = []
    max_steps = max_steps or 20 * len(env.inst.legs) + 100

    for _ in range(max_steps):
        alive = [b for b in beams if not b.done]
        if not alive:
            break
        qs = _batched_q(net, device, [b.obs for b in alive])
        expansions: list[tuple[Beam, int]] = []
        for b, q in zip(alive, qs):
            valid = np.flatnonzero(b.obs["mask"])
            top = valid[np.argsort(q[valid])[::-1]][:branch]
            for a in top:
                expansions.append((b, int(a)))

        children: list[Beam] = []
        for b, a in expansions:
            child_env = b.env.clone()
            cobs, r, done, info = child_env.step(a)
            child = Beam(0.0, b.cum_reward + r, child_env,
                         None if done else cobs, done,
                         info if done else None, b.actions + (a,))
            children.append(child)

        # score: realized return + value estimate of the next state
        open_children = [c for c in children if not c.done]
        if open_children:
            next_qs = _batched_q(net, device, [c.obs for c in open_children])
            for c, q in zip(open_children, next_qs):
                valid = np.flatnonzero(c.obs["mask"])
                c.score = c.cum_reward + (float(q[valid].max()) if valid.size else 0.0)
        for c in children:
            if c.done:
                c.score = c.cum_reward
                finished.append(c)

        pool = sorted([c for c in children if not c.done], reverse=True)
        beams = pool[:beam_width]
        # prune finished set to what could still win
        finished = sorted(finished, reverse=True)[:beam_width]
        if not beams:
            break

    if not finished:
        raise RuntimeError("beam search ended with no finished trajectory")
    best = max(finished, key=lambda b: b.cum_reward)
    summary = best.info["episode"]
    summary["reward_total"] = best.cum_reward
    summary["search"] = {"algo": "beam", "beam_width": beam_width, "branch": branch}
    summary["_env"] = best.env       # winning clone (pairings, stats) for callers
    summary["_actions"] = best.actions   # replayable plan (see replay_plan)
    return summary


def _greedy_dive(env: CrewPairingEnv, net, device, obs, g: float = 0.0,
                 actions: tuple = ()) -> tuple[float, CrewPairingEnv, dict, tuple]:
    """Complete a trajectory from (env, obs) by argmax-Q. Mutates env."""
    while True:
        q = _batched_q(net, device, [obs])[0]
        valid = np.flatnonzero(obs["mask"])
        a = int(valid[np.argmax(q[valid])])
        obs, r, done, info = env.step(a)
        g += r
        actions = actions + (a,)
        if done:
            ep = info["episode"]
            ep["reward_total"] = g
            return (g, env, ep, actions)


def astar_rollout(env: CrewPairingEnv, net, device, node_budget: int = 1500,
                  open_cap: int = 256, branch: int = 6) -> dict:
    """Anytime A*-style best-first search (see module docstring for the
    admissibility caveat). Expands the globally best f = g + h node, h = the
    network's max-Q of the node; children of each expansion are evaluated in
    one batched forward.

    The incumbent solution is seeded with a full greedy dive before best-first
    exploration starts, so the result is **never worse than greedy decoding**
    — the node budget is pure upside. (Without this, an inconsistent learned h
    makes plain best-first thrash between shallow optimistic nodes and can
    return worse-than-greedy solutions.) A dive from the single best open node
    also finishes the search, so a full solution is always returned."""
    net.eval()
    obs = env.reset()
    root = env.clone()
    root_obs = {k: v.copy() for k, v in obs.items()}
    root_q = _batched_q(net, device, [root_obs])[0]
    root_h = float(root_q[root_obs["mask"]].max())
    tick = 0                               # heap tie-breaker
    # heap entries: (-f, tick, g, env, obs, q, actions)
    heap = [(-(0.0 + root_h), tick, 0.0, root, root_obs, root_q, ())]

    # incumbent: complete greedy solution — search can only improve on it
    dive_env = env.clone()
    dive_obs = {k: v.copy() for k, v in root_obs.items()}
    best_done: tuple[float, CrewPairingEnv, dict, tuple] | None = \
        _greedy_dive(dive_env, net, device, dive_obs)
    expansions = 0

    while heap and expansions < node_budget:
        neg_f, _, g, node_env, node_obs, q, actions = heapq.heappop(heap)
        if best_done is not None and -neg_f <= best_done[0]:
            break                          # nothing ahead can beat the best done
        expansions += 1
        valid = np.flatnonzero(node_obs["mask"])
        top = valid[np.argsort(q[valid])[::-1]][:branch]

        children = []
        for a in top:
            child_env = node_env.clone()
            cobs, r, done, info = child_env.step(int(a))
            g2 = g + r
            if done:
                if best_done is None or g2 > best_done[0]:
                    ep = info["episode"]
                    ep["reward_total"] = g2
                    best_done = (g2, child_env, ep, actions + (int(a),))
            else:
                children.append((g2, child_env, cobs, actions + (int(a),)))
        if children:
            child_qs = _batched_q(net, device, [c[2] for c in children])
            for (g2, cenv, cobs, cact), cq in zip(children, child_qs):
                v = np.flatnonzero(cobs["mask"])
                h = float(cq[v].max()) if v.size else 0.0
                tick += 1
                heapq.heappush(heap, (-(g2 + h), tick, g2, cenv, cobs, cq, cact))
        if len(heap) > open_cap:           # bound memory: keep the best open nodes
            heap = heapq.nsmallest(open_cap, heap)
            heapq.heapify(heap)

    # budget spent: give the most promising open node a chance to finish and
    # beat the incumbent
    if heap:
        _, _, g, node_env, node_obs, q, actions = heapq.heappop(heap)
        candidate = _greedy_dive(node_env, net, device, node_obs, g, actions)
        if candidate[0] > best_done[0]:
            best_done = candidate

    g, env_won, summary, actions = best_done
    summary["search"] = {"algo": "astar", "node_budget": node_budget,
                         "open_cap": open_cap, "branch": branch,
                         "expansions": expansions}
    summary["_env"] = env_won
    summary["_actions"] = actions
    return summary


def replay_plan(env: CrewPairingEnv, actions: tuple[int, ...]):
    """Re-execute a recorded action sequence on a fresh env (which records
    events, unlike search clones). Deterministic within a process, so the
    trajectory reproduces exactly. Yields (action, obs, reward, done, info)
    per step for callers that want to stream the solution."""
    obs = env.reset()
    for a in actions:
        assert obs["mask"][a], "recorded plan diverged from env state"
        obs, r, done, info = env.step(a)
        yield a, obs, r, done, info
