"""Python ports of the GERAD C++ generators (seeded and deterministic).

- generate_vacations  <- preferredVacations.cpp
- generate_preferences <- EmployeeLegPreferences.cpp

Faithful to the C++ logic (GERAD spec §3.1-3.2) with one intentional change:
we use a seeded RNG instead of srand(time(0)) for reproducibility.

C++ quirks preserved (verified against the source in the repo root):
- vacation duration draw is `rand() % 13 + 2` -> 2..14 days, and the vacation
  spans [startDay 00:00, (startDay+dur) 23:59], i.e. dur+1 calendar days;
- employees with vacations are drawn without replacement from the pooled
  base-weighted employee list;
- preferences: per employee, floor(nbBaseLegs * pct / 100) legs drawn without
  replacement from that base's initial-solution legs (deadheads excluded);
  duplicate legs across pairings stay in the pool, exactly as in the C++.
"""
from __future__ import annotations

import random

from .schemas import Instance, LegPreference, Vacation


def generate_vacations(inst: Instance, pct_employees: float = 30.0,
                       seed: int = 0) -> list[Vacation]:
    rng = random.Random(seed)
    pool: list[str] = []
    for ap in inst.airports.values():
        if ap.is_base:
            pool.extend([ap.code] * ap.nb_employees)
    n_total = len(pool)
    out: list[Vacation] = []
    for i in range(1, int(n_total * pct_employees / 100) + 1):
        base = pool.pop(rng.randrange(len(pool)))
        dur = rng.randrange(13) + 2               # 2..14 (C++ rand()%13+2)
        start_day = rng.randrange(31 - dur) + 1   # 1..31-dur
        end_day = start_day + dur
        out.append(Vacation(
            employee=f"EMP{i:03d}", base=base, name=f"Vacation_{i:03d}",
            start=(start_day - 1) * 1440,
            end=(end_day - 1) * 1440 + 23 * 60 + 59,
        ))
    return out


def generate_preferences(inst: Instance, pct_airlegs: float = 10.0,
                         seed: int = 0) -> list[LegPreference]:
    rng = random.Random(seed)
    # legs per base from the initial solution, deadheads excluded, dups kept
    legs_per_base: dict[str, list[str]] = {b: [] for b in inst.bases}
    for p in inst.initial_solution:
        if p.base not in legs_per_base:
            continue
        legs_per_base[p.base].extend(
            lid for lid, dh in zip(p.leg_ids, p.deadhead) if not dh)

    out: list[LegPreference] = []
    emp_no = 0
    for ap in inst.airports.values():   # file order, like the C++
        if not ap.is_base:
            continue
        base_legs = legs_per_base.get(ap.code, [])
        n_chosen = int(len(base_legs) * pct_airlegs / 100.0)
        for _ in range(ap.nb_employees):
            emp_no += 1
            temp = list(base_legs)
            chosen = []
            for _ in range(n_chosen):
                chosen.append(temp.pop(rng.randrange(len(temp))))
            out.append(LegPreference(f"EMP{emp_no:03d}", tuple(chosen)))
    return out


def employee_bases_from_generated(vacations: list[Vacation]) -> dict[str, str]:
    return {v.employee: v.base for v in vacations}
