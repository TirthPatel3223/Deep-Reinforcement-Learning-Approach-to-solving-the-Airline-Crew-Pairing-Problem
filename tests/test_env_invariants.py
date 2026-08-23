"""Feasibility invariant: over random masked rollouts, every completed pairing
satisfies ALL §5 rules (verified by an independent re-checker, not the env's own
bookkeeping) and every action taken was unmasked. Zero violations required."""
import math
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from data.schemas import Instance
from env.crew_pairing_env import CrewPairingEnv, FinishedPairing
from env.masking import ConnType, ConstraintParams

CFG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="module")
def constraints_cfg():
    return yaml.safe_load((CFG_DIR / "constraints.yaml").read_text())


@pytest.fixture(scope="module")
def reward_cfg():
    return yaml.safe_load((CFG_DIR / "reward.yaml").read_text())


def verify_pairing(pairing: FinishedPairing, inst: Instance, p: ConstraintParams,
                   dh_max: int = 4, dh_slot: bool = True,
                   dh_credit: float = 0.5):
    """Independent legality re-check of a finished pairing (paper A20-A41 +
    deadhead rules A-M3: no duty-flying contribution, mu^c slot per config,
    >= 1 operated leg, deadhead count capped)."""
    legs = [inst.legs[lid] for lid in pairing.leg_ids]
    dh = list(getattr(pairing, "deadhead", (False,) * len(legs)))
    assert legs[0].dep_airport == pairing.base, "pairing must start at its base"
    assert legs[-1].arr_airport == pairing.base, "pairing must end at its base (A23)"
    assert not dh[0], "pairing must start with an operated leg (A-M3)"
    assert sum(1 for d in dh if not d) >= 1, "all-deadhead pairing (A-M3)"
    assert sum(dh) <= dh_max, "deadheads per pairing (A-M3)"
    duty_flying = legs[0].flying_time
    duty_legs = 1
    duty_start = legs[0].dep_time
    duties = 1
    for i, (prev, cur) in enumerate(zip(legs, legs[1:]), start=1):
        assert cur.dep_airport == prev.arr_airport, "space continuity"
        buf = cur.dep_time - prev.arr_time
        is_duty_conn = p.min_turn <= buf <= p.max_sit
        is_layover = p.min_layover <= buf <= p.max_layover
        assert is_duty_conn or is_layover, f"illegal buffer {buf}"
        fly = 0 if dh[i] else cur.flying_time
        slot = 1 if (not dh[i] or dh_slot) else 0
        if is_layover:
            duties += 1
            duty_flying, duty_legs, duty_start = fly, slot, cur.dep_time
        else:
            duty_flying += fly
            duty_legs += slot
        assert duty_flying <= p.max_duty_flying, "duty flying time (A26)"
        assert duty_legs <= p.max_legs_per_duty, "legs per duty (A29)"
        assert cur.arr_time - duty_start <= p.max_duty_duration, "duty span (A32)"
    assert duties <= p.max_duties_per_pairing, "duties per pairing (A36)"
    tafb = legs[-1].arr_time - legs[0].dep_time
    assert p.min_tafb <= tafb <= p.max_tafb, "TAFB (A40/A41)"
    assert duties == pairing.duties
    # credit ledger: operated full + deadheads at credit_factor (GERAD §1)
    expected = sum((dh_credit if d else 1.0) * l.flying_time / 60.0
                   for l, d in zip(legs, dh))
    assert abs(expected - pairing.credit_hours) < 1e-6, "credit accounting"


def rollout(env: CrewPairingEnv, seed: int, policy: str = "random"):
    rng = random.Random(seed)
    obs = env.reset()
    total = 0.0
    steps = 0
    while True:
        valid = np.flatnonzero(obs["mask"])
        if not valid.size:
            break
        if policy == "random":
            a = int(rng.choice(valid))
        else:  # greedy-earliest: first candidate (close last)
            a = int(valid[-1]) if valid[0] == 0 and valid.size > 1 else int(valid[0])
        obs, r, done, info = env.step(a)
        total += r
        steps += 1
        assert steps < 10 * len(env.inst.legs) + 100, "runaway episode"
        if done:
            return info["episode"], total
    raise AssertionError("episode ended without terminal info")


@pytest.mark.parametrize("crew_class", ["cockpit", "cabin"])
@pytest.mark.parametrize("ep_seed", [0, 1, 2])
def test_feasibility_invariant_random_rollouts(instance1, constraints_cfg,
                                               reward_cfg, crew_class, ep_seed):
    env = CrewPairingEnv(instance1, constraints_cfg, reward_cfg, crew_class)
    p = env.params
    summary, _ = rollout(env, seed=ep_seed)

    covered = []
    for pairing in env.pairings:
        verify_pairing(pairing, instance1, p, dh_max=env.dh_max,
                       dh_slot=env.dh_slot, dh_credit=env.dh_credit)
        covered.extend(l for l, d in zip(pairing.leg_ids, pairing.deadhead) if not d)
    assert len(covered) == len(set(covered)), "a leg operated twice"
    assert len(covered) == summary["covered"]
    # coverage accounting: covered + dead + uncovered == all legs
    assert summary["covered"] + summary["dead"] + len(env.uncovered) == len(instance1.legs)

    # capacity invariants
    for b, used in env.credit_used.items():
        cap = env.credit_cap[b]
        if not math.isinf(cap):
            assert used <= cap + 1e-6, f"credit cap breached at {b}"
    assert all(v >= 0 for v in env.avail_left.values()), "availability went negative"

    # every completed pairing consumed availability on its duty-start days
    consumed: dict[tuple[str, int], int] = {}
    for pairing in env.pairings:
        legs = [instance1.legs[l] for l in pairing.leg_ids]
        day = legs[0].dep_time // 1440 + 1
        consumed[(pairing.base, day)] = consumed.get((pairing.base, day), 0) + 1
        for prev, cur in zip(legs, legs[1:]):
            if cur.dep_time - prev.arr_time >= p.min_layover:
                d = cur.dep_time // 1440 + 1
                consumed[(pairing.base, d)] = consumed.get((pairing.base, d), 0) + 1
    for key, n in consumed.items():
        assert env._eff_avail[key] - env.avail_left[key] == n, f"availability ledger {key}"


def test_feasibility_invariant_with_delay_prediction(instance1, constraints_cfg,
                                                     reward_cfg):
    cfg = dict(reward_cfg)
    cfg["use_delay_prediction"] = True
    env = CrewPairingEnv(instance1, constraints_cfg, cfg, "cockpit")
    assert env.id_threshold > 0
    summary, _ = rollout(env, seed=3)
    for pairing in env.pairings:
        verify_pairing(pairing, instance1, env.params)


def test_masked_action_rejected(instance1, constraints_cfg, reward_cfg):
    env = CrewPairingEnv(instance1, constraints_cfg, reward_cfg)
    obs = env.reset()
    bad = int(np.flatnonzero(~obs["mask"])[0])
    with pytest.raises(AssertionError):
        env.step(bad)


def test_rollout_on_perturbed_instance(instance1, constraints_cfg, reward_cfg):
    from data.synth_perturb import perturb
    inst = perturb(instance1, seed=11)
    env = CrewPairingEnv(inst, constraints_cfg, reward_cfg)
    summary, _ = rollout(env, seed=4)
    for pairing in env.pairings:
        verify_pairing(pairing, inst, env.params)
    assert 0.0 < summary["coverage"] <= 1.0
