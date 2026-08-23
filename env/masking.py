"""Feasibility rules and action masking for sequential pairing construction.

Every legality rule from Ding et al. 2025 Appendix C.2 (see docs/paper_notes.md
section (d)) and the GERAD base constraints lives here, so the agent can only
ever construct feasible pairings. Times in horizon minutes.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from enum import IntEnum

from data.schemas import Instance, Leg


class ConnType(IntEnum):
    INFEASIBLE = 0
    SHORT = 1     # min_turn <= buf < min_sit  (same-aircraft proxy; paper B^f_s)
    SIT = 2       # min_sit <= buf <= max_sit  (within duty; paper B^f_1)
    LAYOVER = 3   # min_layover <= buf <= max_layover (duty break; paper B^f_2)


@dataclass(frozen=True)
class ConstraintParams:
    """Numeric thresholds for one crew class (config/constraints.yaml)."""
    min_turn: int
    min_sit: int
    max_sit: int
    min_layover: int
    max_layover: int
    max_duty_flying: int
    max_legs_per_duty: int
    max_duty_duration: int
    max_duties_per_pairing: int
    min_tafb: int
    max_tafb: int

    @classmethod
    def from_config(cls, cfg: dict, crew_class: str) -> "ConstraintParams":
        c, d = cfg["connection"], cfg[crew_class]
        return cls(
            min_turn=c["min_turn_time"], min_sit=c["min_sit_time"],
            max_sit=c["max_sit_time"], min_layover=c["min_layover"],
            max_layover=c["max_layover"],
            max_duty_flying=d["max_duty_flying_time"],
            max_legs_per_duty=d["max_legs_per_duty"],
            max_duty_duration=d["max_duty_duration"],
            max_duties_per_pairing=d["max_duties_per_pairing"],
            min_tafb=d["min_tafb"], max_tafb=d["max_tafb"],
        )


def classify_connection(arr_airport: str, arr_time: int, leg: Leg,
                        p: ConstraintParams) -> ConnType:
    """Connection type between the current position and a candidate next leg."""
    if leg.dep_airport != arr_airport:
        return ConnType.INFEASIBLE
    buf = leg.dep_time - arr_time
    if p.min_turn <= buf < p.min_sit:
        return ConnType.SHORT
    if p.min_sit <= buf <= p.max_sit:
        return ConnType.SIT
    if p.min_layover <= buf <= p.max_layover:
        return ConnType.LAYOVER
    return ConnType.INFEASIBLE


@dataclass
class PairingState:
    """Accumulators of the open pairing (paper's u^c, mu^c, lambda, v, eta)."""
    base: str
    leg_ids: list[str] = field(default_factory=list)
    conn_types: list[ConnType] = field(default_factory=list)  # per appended leg (START for first)
    deadhead_flags: list[bool] = field(default_factory=list)  # parallel to leg_ids
    cur_airport: str = ""
    cur_time: int = 0            # arrival time of last leg
    first_dep: int = 0           # pairing start (eta anchor)
    duty_first_dep: int = 0      # current duty start (lambda anchor)
    duty_flying: int = 0         # u^c (operated flying only; deadheads excluded, A-M3)
    duty_legs: int = 0           # mu^c
    duties: int = 1              # v
    operated: int = 0            # legs actually flown (CLOSE requires >= 1)
    dh_count: int = 0            # deadheads used in this pairing

    @property
    def tafb(self) -> int:
        return self.cur_time - self.first_dep


def start_state(leg: Leg) -> PairingState:
    return PairingState(
        base=leg.dep_airport, leg_ids=[leg.leg_id], conn_types=[ConnType.SIT],
        deadhead_flags=[False],
        cur_airport=leg.arr_airport, cur_time=leg.arr_time,
        first_dep=leg.dep_time, duty_first_dep=leg.dep_time,
        duty_flying=leg.flying_time, duty_legs=1, duties=1, operated=1)


def check_append(ps: PairingState, leg: Leg, p: ConstraintParams,
                 deadhead: bool = False,
                 count_dh_in_legs: bool = True) -> ConnType:
    """Return the connection type if appending `leg` keeps the pairing legal,
    else ConnType.INFEASIBLE. Deadheads (A-M3): excluded from duty flying time
    u^c, included in duty span/TAFB by timestamps, and occupy a mu^c leg slot
    when count_dh_in_legs. Capacity checks (credit/availability) are the env's
    responsibility — they depend on instance-level counters."""
    ct = classify_connection(ps.cur_airport, ps.cur_time, leg, p)
    if ct == ConnType.INFEASIBLE:
        return ct
    slot = 1 if (not deadhead or count_dh_in_legs) else 0
    fly = 0 if deadhead else leg.flying_time
    if ct in (ConnType.SIT, ConnType.SHORT):
        if ps.duty_flying + fly > p.max_duty_flying:
            return ConnType.INFEASIBLE
        if ps.duty_legs + slot > p.max_legs_per_duty:
            return ConnType.INFEASIBLE
        if leg.arr_time - ps.duty_first_dep > p.max_duty_duration:
            return ConnType.INFEASIBLE
    else:  # LAYOVER: new duty
        if ps.duties + 1 > p.max_duties_per_pairing:
            return ConnType.INFEASIBLE
        if leg.arr_time - leg.dep_time > p.max_duty_duration:
            return ConnType.INFEASIBLE
        if fly > p.max_duty_flying:
            return ConnType.INFEASIBLE
    if leg.arr_time - ps.first_dep > p.max_tafb:
        return ConnType.INFEASIBLE
    return ct


def apply_append(ps: PairingState, leg: Leg, ct: ConnType,
                 deadhead: bool = False, count_dh_in_legs: bool = True) -> None:
    ps.leg_ids.append(leg.leg_id)
    ps.conn_types.append(ct)
    ps.deadhead_flags.append(deadhead)
    slot = 1 if (not deadhead or count_dh_in_legs) else 0
    fly = 0 if deadhead else leg.flying_time
    if ct == ConnType.LAYOVER:
        ps.duties += 1
        ps.duty_first_dep = leg.dep_time
        ps.duty_flying = fly
        ps.duty_legs = slot
    else:
        ps.duty_flying += fly
        ps.duty_legs += slot
    if deadhead:
        ps.dh_count += 1
    else:
        ps.operated += 1
    ps.cur_airport = leg.arr_airport
    ps.cur_time = leg.arr_time


def can_close(ps: PairingState, p: ConstraintParams) -> bool:
    """Pairing must end at its base (A23) with TAFB >= eta_min (A40) and must
    contain at least one operated leg (an all-deadhead pairing is void, A-M3)."""
    return (ps.cur_airport == ps.base and ps.tafb >= p.min_tafb
            and ps.operated >= 1)


def duty_start_day(dep_time: int) -> int:
    """Calendar day (1..31) on which a duty starts — the day whose availability
    it consumes (GERAD §3.4.2 counts duties per base per day; A-F4)."""
    return dep_time // 1440 + 1


class ReturnReachability:
    """Per-base reachability over the connection DAG: from which legs can a
    pairing still get back to base via feasible-buffer connections? Stranding
    guard (ignores duty/TAFB/credit accumulators; see docs/mdp_design.md).

    `alive` restricts the DAG to a subset of leg ids (the env recomputes over
    the uncovered set each time a pairing terminates, so the guard tracks
    coverage progress; within one pairing only its own legs go stale).

    `max_hops` bounds the search to "reachable within N further connections"
    instead of the full transitive closure. This matters once deadheads are
    enabled: with deadheads, a crew can ride literally any leg, so unbounded
    reachability answers "yes" almost everywhere in a well-connected network —
    including via chains far longer than any pairing's duty/TAFB budget could
    actually complete. That over-permissiveness let pairings wander deep into
    unrecoverable states before failing (see docs/results.md, "deadhead
    stranding regression"). `None` = unbounded (pre-deadhead behavior)."""

    def __init__(self, inst: Instance, p: ConstraintParams,
                 alive: set[str] | None = None, max_hops: int | None = None):
        legs = [l for l in inst.legs_sorted()
                if alive is None or l.leg_id in alive]
        by_dep_airport: dict[str, list[tuple[int, str]]] = {}
        for l in legs:
            by_dep_airport.setdefault(l.dep_airport, []).append((l.dep_time, l.leg_id))
        for v in by_dep_airport.values():
            v.sort()

        def successors(leg: Leg, good: set[str]) -> bool:
            cands = by_dep_airport.get(leg.arr_airport, [])
            lo = bisect.bisect_left(cands, (leg.arr_time + p.min_turn, ""))
            hi = bisect.bisect_right(cands, (leg.arr_time + p.max_layover, "￿"))
            for k in range(lo, hi):
                dep_t, lid = cands[k]
                buf = dep_t - leg.arr_time
                feasible_buf = (p.min_turn <= buf <= p.max_sit
                                or p.min_layover <= buf <= p.max_layover)
                if feasible_buf and lid in good:
                    return True
            return False

        self._reach: dict[str, set[str]] = {}
        for base in inst.bases:
            if max_hops is None:
                # single backward pass computes the full transitive closure
                good: set[str] = set()
                for leg in sorted(legs, key=lambda l: -l.dep_time):
                    if leg.arr_airport == base or successors(leg, good):
                        good.add(leg.leg_id)
            else:
                # forward hop-by-hop expansion, frozen to the PREVIOUS hop's
                # set each round so `good` after r rounds means "reachable
                # within <= r further connections"
                good = {l.leg_id for l in legs if l.arr_airport == base}
                for _ in range(max_hops):
                    frontier = good
                    new_good = set(frontier)
                    for leg in legs:
                        if leg.leg_id not in frontier and successors(leg, frontier):
                            new_good.add(leg.leg_id)
                    if new_good == good:
                        break   # converged before the hop budget
                    good = new_good
            self._reach[base] = good

    def can_return(self, base: str, leg_id: str) -> bool:
        return leg_id in self._reach[base]
