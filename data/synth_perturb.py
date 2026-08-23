"""Instance perturbation: derive many training instances from one base instance.

We never invent a flight network from scratch; every derived instance is the
base GERAD instance with bounded, validity-preserving perturbations:

- time jitter: shift each leg's dep/arr together by +/- jitter_minutes
  (duration preserved; legs stay within the horizon);
- leg subsampling: drop a random fraction of legs (coverage is always measured
  relative to the instance's own leg set);
- availability resampling: scale each (base, day) cell by a factor in
  [1-avail_jitter, 1+avail_jitter], floored at 1 crew;
- credit-cap resampling: scale each base cap by a factor in
  [1-credit_jitter, 1+credit_jitter];
- preferences/vacations: regenerated with the derived instance's seed
  (Python ports of the GERAD generators).

Split policy: seed 0 is the untouched base instance and belongs to the eval
split; derived seeds are split by hash so train/eval never share a seed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

from .generators import generate_preferences, generate_vacations
from .schemas import CreditConstraint, CrewAvailability, Instance, Leg

HORIZON_END = 32 * 1440  # allow red-eye arrivals on Feb 1 (A-D8)


@dataclass(frozen=True)
class PerturbConfig:
    jitter_minutes: int = 20
    drop_leg_frac: float = 0.05
    avail_jitter: float = 0.10
    credit_jitter: float = 0.05
    pct_employees_vacation: float = 30.0   # GERAD params.txt default
    pct_airlegs_preferred: float = 10.0    # GERAD params.txt default
    n_train: int = 40
    n_eval: int = 8


def perturb(base: Instance, seed: int, cfg: PerturbConfig = PerturbConfig()) -> Instance:
    """Derive instance `seed` from `base`. seed=0 returns the base instance
    (plus generated preferences/vacations if it has none)."""
    rng = random.Random((hash(base.name) & 0xFFFF) * 100_003 + seed)

    if seed == 0:
        legs = dict(base.legs)
        credit = base.credit
        avail = base.availability
    else:
        legs = {}
        keep = 1.0 - cfg.drop_leg_frac
        for leg in base.legs_sorted():
            if rng.random() > keep:
                continue
            lo = -min(cfg.jitter_minutes, leg.dep_time)
            hi = min(cfg.jitter_minutes, HORIZON_END - leg.arr_time)
            shift = rng.randint(lo, hi) if hi >= lo else 0
            legs[leg.leg_id] = replace(leg, dep_time=leg.dep_time + shift,
                                       arr_time=leg.arr_time + shift)
        credit = None
        if base.credit:
            caps = {b: v * rng.uniform(1 - cfg.credit_jitter, 1 + cfg.credit_jitter)
                    for b, v in base.credit.max_credit_hours.items()}
            credit = CreditConstraint(base.credit.slack_pct,
                                      base.credit.distribution_label, caps,
                                      base.credit.scenarios)
        avail = None
        if base.availability:
            table = {
                day: {b: max(1, round(n * rng.uniform(1 - cfg.avail_jitter,
                                                      1 + cfg.avail_jitter)))
                      for b, n in row.items()}
                for day, row in base.availability.table.items()
            }
            avail = CrewAvailability(base.availability.slack_pct,
                                     base.availability.bases, table)

    inst = Instance(
        name=f"{base.name}#s{seed}",
        airports=base.airports,
        legs=legs,
        credit=credit,
        availability=avail,
        initial_solution=[p for p in base.initial_solution
                          if all(l in legs for l in p.leg_ids)],
        employee_base=base.employee_base,
    )
    inst.vacations = generate_vacations(inst, cfg.pct_employees_vacation, seed=seed)
    prefs = generate_preferences(inst, cfg.pct_airlegs_preferred, seed=seed)
    # keep only preferences whose legs survived the subsampling
    inst.preferences = [replace(p, leg_ids=tuple(l for l in p.leg_ids if l in legs))
                        for p in prefs]
    return inst


def make_splits(base: Instance, cfg: PerturbConfig = PerturbConfig()
                ) -> tuple[list[int], list[int]]:
    """Deterministic disjoint train/eval seed lists. Seed 0 (the pristine base
    instance) is always in eval."""
    train = list(range(1, cfg.n_train + 1))
    eval_ = [0] + list(range(cfg.n_train + 1, cfg.n_train + cfg.n_eval))
    return train, eval_
