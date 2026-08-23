"""Gymnasium-style environment: sequential pairing construction over a 31-day
GERAD instance for one crew class. See docs/mdp_design.md for the full design.

Action space (discrete, size max_actions):
    0             CLOSE the open pairing at its base
    1..K-1        START a pairing with candidate leg i (no pairing open), or
                  APPEND candidate leg i (pairing open)
Masked actions are never selectable; all §5 legality lives in the mask.

Observation:
    tokens  float32 [K, F]   per-action feature tokens (token 0 = CLOSE)
    mask    bool    [K]      valid actions
    global  float32 [G]      instance/episode context
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

import numpy as np

from data.schemas import Instance, Leg

from .delay_risk import DelayRiskConfig, DelayRiskModel, compute_id_threshold
from .masking import (ConnType, ConstraintParams, PairingState, ReturnReachability,
                      apply_append, can_close, check_append, duty_start_day,
                      start_state)
from .reward import RewardBreakdown, RewardComputer

TOKEN_FEATURES = [
    "act_close", "act_start", "act_sit", "act_short", "act_layover",   # 0-4
    "dep_airport_idx", "arr_airport_idx", "dep_is_base", "arr_is_base",  # 5-8
    "day_norm", "dep_sin", "dep_cos", "arr_sin", "arr_cos", "dur_norm",  # 9-14
    "buffer_norm", "is_critical", "is_ncc", "delay_risk",                # 15-18
    "duty_flying_ratio", "duty_legs_ratio", "duty_span_ratio",           # 19-21
    "duties_ratio", "tafb_ratio",                                        # 22-23
    "credit_remaining", "avail_remaining", "pref_score",                 # 24-26
    "arr_is_pairing_base", "can_return",                                 # 27-28
    "act_deadhead",                                                      # 29
]
GLOBAL_FEATURES = [
    "coverage", "horizon_frac", "pairing_open", "pairing_len",
    "duties_ratio", "tafb_ratio", "credit_remaining_mean",
    "avail_remaining_mean", "crew_class", "uncovered_frac",
]
N_TOKEN_FEATURES = len(TOKEN_FEATURES)
N_GLOBAL_FEATURES = len(GLOBAL_FEATURES)
HORIZON_END = 32 * 1440


@dataclass
class FinishedPairing:
    base: str
    leg_ids: tuple[str, ...]
    conn_types: tuple[int, ...]
    deadhead: tuple[bool, ...]     # parallel to leg_ids
    credit_hours: float            # operated + credit_factor x deadhead hours
    tafb: int
    duties: int


@dataclass
class EpisodeStats:
    n_legs: int = 0
    covered: int = 0
    dead: int = 0
    pairings: int = 0
    stranded: int = 0
    short_connections: int = 0
    critical_connections: int = 0
    nccs: int = 0
    deadheads: int = 0
    reward_total: float = 0.0
    reward_terms: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return self.covered / max(1, self.n_legs)


class CrewPairingEnv:
    def __init__(self, inst: Instance, constraints_cfg: dict, reward_cfg: dict,
                 crew_class: str = "cockpit", max_actions: int = 64):
        self.inst = inst
        self.crew_class = crew_class
        self.max_actions = max_actions
        self.params = ConstraintParams.from_config(constraints_cfg, crew_class)
        rb = constraints_cfg.get("robustness", {})
        self.crit_thresh = rb.get("critical_buffer_threshold", 15)
        self.use_delay = bool(reward_cfg.get("use_delay_prediction", False))
        self.delay_model = DelayRiskModel(inst, DelayRiskConfig()) if self.use_delay else None
        id_thr = compute_id_threshold(inst, self.delay_model, self.params,
                                      rb.get("ncc_id_percentile", 95)) if self.use_delay else 0.0
        self.id_threshold = id_thr
        self.reward = RewardComputer(reward_cfg, inst, self.params,
                                     self.delay_model, id_thr, self.crit_thresh)
        dh = constraints_cfg.get("deadheads", {})
        self.use_dh = bool(dh.get("enabled", False))
        self.dh_max = dh.get("max_per_pairing", 4)
        self.dh_slot = bool(dh.get("count_in_duty_legs", True))
        self.dh_credit = dh.get("credit_factor", 0.5)
        self.dh_reserved = dh.get("reserved_action_slots", 12)
        self.dh_reach_hops = dh.get("max_reach_hops", 8)
        # with deadheads a pairing can ride ANY leg, so unbounded reachability
        # is nearly always true; bound it to a plausible number of further
        # connections instead (masking.ReturnReachability, max_hops) so the
        # guard still means something. Without deadheads, reachability tracks
        # the uncovered set and is refreshed per pairing (unbounded is fine
        # there — only operable legs are candidates, which is already scarce).
        self.reach = ReturnReachability(inst, self.params)
        self.reach_all = (ReturnReachability(inst, self.params,
                                             max_hops=self.dh_reach_hops)
                          if self.use_dh else None)

        self.airport_idx = {code: i for i, code in enumerate(sorted(inst.airports))}
        self.bases = inst.bases
        self._legs_by_dep_airport: dict[str, list[tuple[int, str]]] = {}
        for l in inst.legs.values():
            self._legs_by_dep_airport.setdefault(l.dep_airport, []).append(
                (l.dep_time, l.leg_id))
        for v in self._legs_by_dep_airport.values():
            v.sort()
        # legs that depart from a base, in dep-time order (START candidates)
        self._base_dep_legs = sorted(
            (l.dep_time, l.leg_id) for l in inst.legs.values()
            if l.dep_airport in self.bases)
        # effective availability = min(table, employees - on_vacation) (A-F5)
        vac_count = {(b, d): 0 for b in self.bases for d in range(1, 32)}
        for v in inst.vacations:
            for d in range(v.start // 1440 + 1, min(31, v.end // 1440 + 1) + 1):
                if (v.base, d) in vac_count:
                    vac_count[(v.base, d)] += 1
        emp = {a.code: a.nb_employees for a in inst.airports.values() if a.is_base}
        self._eff_avail: dict[tuple[str, int], int] = {}
        for b in self.bases:
            for d in range(1, 32):
                table = inst.availability.table[d][b] if inst.availability else emp[b]
                self._eff_avail[(b, d)] = max(0, min(table, emp[b] - vac_count[(b, d)]))
        self._avail_total0 = sum(self._eff_avail.values()) or 1
        self.credit_cap = dict(inst.credit.max_credit_hours) if inst.credit else \
            {b: float("inf") for b in self.bases}

    # ------------------------------------------------------------------ clone

    def clone(self) -> "CrewPairingEnv":
        """Cheap copy for search: instance-static structures are shared by
        reference, mutable episode state is copied. Clones do not record
        events (search branches would pollute the trace)."""
        c = object.__new__(CrewPairingEnv)
        c.__dict__.update(self.__dict__)          # share static refs
        c.uncovered = set(self.uncovered)
        c.dead = set(self.dead)
        if self.ps is None:
            c.ps = None
        else:
            c.ps = PairingState(
                base=self.ps.base, leg_ids=list(self.ps.leg_ids),
                conn_types=list(self.ps.conn_types),
                deadhead_flags=list(self.ps.deadhead_flags),
                cur_airport=self.ps.cur_airport, cur_time=self.ps.cur_time,
                first_dep=self.ps.first_dep, duty_first_dep=self.ps.duty_first_dep,
                duty_flying=self.ps.duty_flying, duty_legs=self.ps.duty_legs,
                duties=self.ps.duties, operated=self.ps.operated,
                dh_count=self.ps.dh_count)
        c._ps_consumed = list(self._ps_consumed)
        c.credit_used = dict(self.credit_used)
        c.avail_left = dict(self.avail_left)
        c.pairings = list(self.pairings)          # FinishedPairing is frozen-ish
        st = self.stats
        c.stats = EpisodeStats(
            n_legs=st.n_legs, covered=st.covered, dead=st.dead,
            pairings=st.pairings, stranded=st.stranded,
            short_connections=st.short_connections,
            critical_connections=st.critical_connections, nccs=st.nccs,
            deadheads=st.deadheads, reward_total=st.reward_total,
            reward_terms=dict(st.reward_terms))
        c.events = []
        c.record_events = False
        c._cands = list(self._cands)
        c._mask = self._mask.copy()
        return c

    # ------------------------------------------------------------------ reset

    def reset(self) -> dict:
        self.uncovered: set[str] = set(self.inst.legs)
        self.dead: set[str] = set()
        self.ps: PairingState | None = None
        self._ps_consumed: list[tuple[str, int]] = []   # (base, day) availability holds
        self._ps_flying = 0
        self._ps_credit = 0.0
        self.credit_used = {b: 0.0 for b in self.bases}
        self.avail_left = dict(self._eff_avail)
        self.pairings: list[FinishedPairing] = []
        self.stats = EpisodeStats(n_legs=len(self.inst.legs))
        self.events: list[dict] = []
        self._step_no = 0
        self._frontier = 0
        self._cands: list[tuple[Leg, ConnType]] = []
        self._refresh_reach()
        return self._build_obs()

    def _refresh_reach(self) -> None:
        """Recompute the stranding guard over the current uncovered set
        (cheap backward DP; see masking.ReturnReachability). With deadheads
        enabled the static all-legs reachability stays valid forever."""
        if not self.use_dh:
            self.reach = ReturnReachability(self.inst, self.params, alive=self.uncovered)

    def _can_get_home(self, base: str, leg: Leg) -> bool:
        if leg.arr_airport == base:
            return True
        r = self.reach_all if self.use_dh else self.reach
        return r.can_return(base, leg.leg_id)

    # ------------------------------------------------------------ candidates

    def _credit_ok(self, base: str, leg: Leg, factor: float = 1.0) -> bool:
        return self.credit_used[base] + factor * leg.flying_time / 60.0 \
            <= self.credit_cap[base] + 1e-9

    def _simulate(self, ps: PairingState | None, leg: Leg, ct: ConnType,
                  dh: bool = False) -> PairingState:
        """Light accumulator-only copy after appending `leg` (no leg_ids)."""
        fly = 0 if dh else leg.flying_time
        slot = 1 if (not dh or self.dh_slot) else 0
        if ps is None:
            return PairingState(base=leg.dep_airport, cur_airport=leg.arr_airport,
                                cur_time=leg.arr_time, first_dep=leg.dep_time,
                                duty_first_dep=leg.dep_time,
                                duty_flying=leg.flying_time, duty_legs=1, duties=1,
                                operated=1)
        if ct == ConnType.LAYOVER:
            duty_first, flying, nlegs, duties = (leg.dep_time, fly, slot,
                                                 ps.duties + 1)
        else:
            duty_first, flying, nlegs, duties = (ps.duty_first_dep,
                                                 ps.duty_flying + fly,
                                                 ps.duty_legs + slot, ps.duties)
        return PairingState(base=ps.base, cur_airport=leg.arr_airport,
                            cur_time=leg.arr_time, first_dep=ps.first_dep,
                            duty_first_dep=duty_first, duty_flying=flying,
                            duty_legs=nlegs, duties=duties,
                            operated=ps.operated + (0 if dh else 1),
                            dh_count=ps.dh_count + (1 if dh else 0))

    def _viable(self, sim: PairingState) -> bool:
        """1-step lookahead stranding guard: after the append, the pairing can
        either close at base or continue with at least one legal leg (operated,
        or a deadhead when enabled). Applies the SAME capacity checks as the
        candidate filter — a continuation whose layover lands on an
        availability-exhausted base-day, or that breaches the credit cap, is
        not an escape route (this omission was the main strand source)."""
        if can_close(sim, self.params):
            return True
        cands = self._legs_by_dep_airport.get(sim.cur_airport, [])
        lo = bisect.bisect_left(cands, (sim.cur_time + self.params.min_turn, ""))
        hi = bisect.bisect_right(cands, (sim.cur_time + self.params.max_layover, "￿"))
        allow_dh = self.use_dh and sim.dh_count < self.dh_max
        for k in range(lo, hi):
            _, lid = cands[k]
            leg2 = self.inst.legs[lid]
            operable = lid in self.uncovered
            if not operable and not allow_dh:
                continue
            for dh2 in ((False, True) if (operable and allow_dh)
                        else ((not operable,))):
                ct2 = check_append(sim, leg2, self.params, deadhead=dh2,
                                   count_dh_in_legs=self.dh_slot)
                if ct2 == ConnType.INFEASIBLE:
                    continue
                if not self._credit_ok(sim.base, leg2,
                                       self.dh_credit if dh2 else 1.0):
                    continue
                if ct2 == ConnType.LAYOVER and \
                        self.avail_left[(sim.base, duty_start_day(leg2.dep_time))] <= 0:
                    continue
                if self._can_get_home(sim.base, leg2):
                    return True
        return False

    def _start_candidates(self) -> list[tuple[Leg, ConnType, bool]]:
        """Pairings start with an OPERATED leg from a base (deadhead starts
        disallowed, A-M3)."""
        out = []
        for dep_t, lid in self._base_dep_legs:
            if lid not in self.uncovered:
                continue
            leg = self.inst.legs[lid]
            b = leg.dep_airport
            if self.avail_left[(b, duty_start_day(leg.dep_time))] <= 0:
                continue
            if not self._credit_ok(b, leg):
                continue
            if not self._can_get_home(b, leg):
                continue
            if not self._viable(self._simulate(None, leg, ConnType.SIT)):
                continue
            out.append((leg, ConnType.SIT, False))  # START uses SIT slot semantics
            if len(out) >= self.max_actions - 1:
                break
        return out

    def _append_candidates(self) -> list[tuple[Leg, ConnType, bool]]:
        """Feasible continuations: operate an uncovered leg, or (flag-gated)
        deadhead on ANY leg in the buffer window. Deadhead tokens get
        `dh_reserved` slots so operate candidates cannot crowd them out."""
        ps, p = self.ps, self.params
        cands = self._legs_by_dep_airport.get(ps.cur_airport, [])
        lo = bisect.bisect_left(cands, (ps.cur_time + p.min_turn, ""))
        hi = bisect.bisect_right(cands, (ps.cur_time + p.max_layover, "￿"))
        allow_dh = self.use_dh and ps.dh_count < self.dh_max
        ops: list[tuple[Leg, ConnType, bool]] = []
        dhs: list[tuple[Leg, ConnType, bool]] = []
        K = self.max_actions - 1
        op_cap = K - self.dh_reserved if allow_dh else K
        for k in range(lo, hi):
            _, lid = cands[k]
            leg = self.inst.legs[lid]
            for dh in ((False, True) if allow_dh else (False,)):
                if not dh and lid not in self.uncovered:
                    continue
                if dh and len(dhs) >= self.dh_reserved:
                    continue
                if not dh and len(ops) >= op_cap:
                    continue
                ct = check_append(ps, leg, p, deadhead=dh,
                                  count_dh_in_legs=self.dh_slot)
                if ct == ConnType.INFEASIBLE:
                    continue
                factor = self.dh_credit if dh else 1.0
                if not self._credit_ok(ps.base, leg, factor):
                    continue
                if ct == ConnType.LAYOVER and \
                        self.avail_left[(ps.base, duty_start_day(leg.dep_time))] <= 0:
                    continue
                if not self._can_get_home(ps.base, leg):
                    continue
                if not self._viable(self._simulate(ps, leg, ct, dh)):
                    continue
                (dhs if dh else ops).append((leg, ct, dh))
            if len(ops) >= op_cap and (not allow_dh or len(dhs) >= self.dh_reserved):
                break
        out = ops + dhs
        out.sort(key=lambda t: t[0].dep_time)
        return out[:K]

    # ------------------------------------------------------------------ step

    def step(self, action: int):
        assert self._mask[action], f"masked action {action} taken"
        self._step_no += 1
        info: dict = {}
        if action == 0:
            r = self._do_close()
        else:
            leg, ct, dh = self._cands[action - 1]
            if self.ps is None:
                r = self._do_start(leg)
            else:
                r = self._do_append(leg, ct, dh)

        obs = self._build_obs()
        # stranding fallback: open pairing with no feasible action at all
        while self.ps is not None and not self._mask.any():
            r_strand = self._do_strand()
            r.penalty += r_strand.penalty
            obs = self._build_obs()

        terminated = self.ps is None and not self._mask.any()
        if terminated:
            rt = self.reward.on_terminal(len(self.uncovered) + len(self.dead))
            r.coverage += rt.coverage
            self._mask[:] = False

        self._account(r)
        info["reward_breakdown"] = r.as_dict()
        info["stats"] = self.stats
        if terminated:
            info["episode"] = self._episode_summary()
        return obs, r.total, terminated, info

    # ------------------------------------------------------------- mutations

    def _do_start(self, leg: Leg) -> RewardBreakdown:
        b = leg.dep_airport
        self.ps = start_state(leg)
        self.uncovered.discard(leg.leg_id)
        day = duty_start_day(leg.dep_time)
        self.avail_left[(b, day)] -= 1
        self._ps_consumed = [(b, day)]
        self.credit_used[b] += leg.flying_time / 60.0
        self._ps_credit = leg.flying_time / 60.0
        self._ps_flying = leg.flying_time
        self.stats.covered += 1
        self.stats.pairings += 1
        r = self.reward.on_start(leg, b)
        self._emit("start", leg=leg.leg_id, base=b, conn=ConnType.SIT, r=r)
        return r

    def _do_append(self, leg: Leg, ct: ConnType, dh: bool = False) -> RewardBreakdown:
        ps = self.ps
        prev = self.inst.legs[ps.leg_ids[-1]]
        buf = leg.dep_time - prev.arr_time
        if dh:
            # deadhead: no coverage/robustness/preference terms (A-M3)
            r = self.reward.on_deadhead(leg)
            self.stats.deadheads += 1
        else:
            r = self.reward.on_append(prev, leg, ct, ps.base)
            if ct == ConnType.SHORT:
                self.stats.short_connections += 1
            elif ct == ConnType.SIT and not self.use_delay and \
                    buf - self.params.min_sit < self.crit_thresh:
                self.stats.critical_connections += 1
            if self.use_delay and ct != ConnType.LAYOVER and self.reward.is_ncc(prev, buf):
                self.stats.nccs += 1
        if ct == ConnType.LAYOVER:
            day = duty_start_day(leg.dep_time)
            self.avail_left[(ps.base, day)] -= 1
            self._ps_consumed.append((ps.base, day))
        apply_append(ps, leg, ct, deadhead=dh, count_dh_in_legs=self.dh_slot)
        credit = (self.dh_credit if dh else 1.0) * leg.flying_time / 60.0
        self.credit_used[ps.base] += credit
        self._ps_credit += credit
        if not dh:
            self.uncovered.discard(leg.leg_id)
            self._ps_flying += leg.flying_time
            self.stats.covered += 1
        self._emit("append", leg=leg.leg_id, base=ps.base, conn=ct, r=r,
                   buffer=buf, dh=dh)
        return r

    def _do_close(self) -> RewardBreakdown:
        ps = self.ps
        r = self.reward.on_close(ps, self._ps_flying)
        self.pairings.append(FinishedPairing(
            base=ps.base, leg_ids=tuple(ps.leg_ids),
            conn_types=tuple(int(c) for c in ps.conn_types),
            deadhead=tuple(ps.deadhead_flags),
            credit_hours=self._ps_credit, tafb=ps.tafb, duties=ps.duties))
        self._emit("close", base=ps.base, legs=len(ps.leg_ids), r=r)
        self.ps = None
        self._ps_consumed = []
        self._ps_flying = 0
        self._ps_credit = 0.0
        self._refresh_reach()
        return r

    def _do_strand(self) -> RewardBreakdown:
        ps = self.ps
        # refund capacity; operated legs become dead (uncoverable), deadheaded
        # legs are unaffected (they were never covered) — docs/mdp_design.md
        for (b, d) in self._ps_consumed:
            self.avail_left[(b, d)] += 1
        self.credit_used[ps.base] -= self._ps_credit
        n_op = 0
        for lid, dh in zip(ps.leg_ids, ps.deadhead_flags):
            if not dh:
                self.dead.add(lid)
                n_op += 1
        self.stats.covered -= n_op
        self.stats.dead += n_op
        self.stats.deadheads -= ps.dh_count
        self.stats.stranded += 1
        self.stats.pairings -= 1
        r = self.reward.on_strand()
        self._emit("strand", base=ps.base, legs=len(ps.leg_ids), r=r)
        self.ps = None
        self._ps_consumed = []
        self._ps_flying = 0
        self._ps_credit = 0.0
        self._refresh_reach()
        return r

    # ------------------------------------------------------------------ obs

    def _build_obs(self) -> dict:
        K, F = self.max_actions, N_TOKEN_FEATURES
        tokens = np.zeros((K, F), dtype=np.float32)
        mask = np.zeros(K, dtype=bool)
        self._cands = (self._append_candidates() if self.ps is not None
                       else self._start_candidates())
        if self.ps is not None and can_close(self.ps, self.params):
            mask[0] = True
            tokens[0] = self._close_token()
        for i, (leg, ct, dh) in enumerate(self._cands, start=1):
            mask[i] = True
            tokens[i] = self._leg_token(leg, ct, dh)
        self._mask = mask
        if self.ps is not None:
            self._frontier = max(self._frontier, self.ps.cur_time)
        return {"tokens": tokens, "mask": mask, "global": self._global_features()}

    def _tod(self, t: int) -> tuple[float, float]:
        frac = (t % 1440) / 1440 * 2 * math.pi
        return math.sin(frac), math.cos(frac)

    def _close_token(self) -> np.ndarray:
        ps, p = self.ps, self.params
        f = np.zeros(N_TOKEN_FEATURES, dtype=np.float32)
        f[0] = 1.0
        f[5] = f[6] = self.airport_idx[ps.cur_airport]
        f[7] = f[8] = 1.0
        f[19] = ps.duty_flying / p.max_duty_flying
        f[20] = ps.duty_legs / p.max_legs_per_duty
        f[21] = (ps.cur_time - ps.duty_first_dep) / p.max_duty_duration
        f[22] = ps.duties / p.max_duties_per_pairing
        f[23] = ps.tafb / p.max_tafb
        f[27] = 1.0
        return f

    def _leg_token(self, leg: Leg, ct: ConnType, dh: bool = False) -> np.ndarray:
        p = self.params
        ps = self.ps
        base = ps.base if ps is not None else leg.dep_airport
        f = np.zeros(N_TOKEN_FEATURES, dtype=np.float32)
        f[29] = float(dh)
        is_start = ps is None
        f[1] = float(is_start)
        f[2] = float(not is_start and ct == ConnType.SIT)
        f[3] = float(ct == ConnType.SHORT)
        f[4] = float(ct == ConnType.LAYOVER)
        f[5] = self.airport_idx[leg.dep_airport]
        f[6] = self.airport_idx[leg.arr_airport]
        f[7] = float(leg.dep_airport in self.bases)
        f[8] = float(leg.arr_airport in self.bases)
        f[9] = leg.day / 31.0
        f[10], f[11] = self._tod(leg.dep_time)
        f[12], f[13] = self._tod(leg.arr_time)
        f[14] = leg.flying_time / p.max_duty_flying
        if not is_start:
            prev = self.inst.legs[ps.leg_ids[-1]]
            buf = leg.dep_time - prev.arr_time
            f[15] = buf / p.max_layover
            if ct != ConnType.LAYOVER:
                f[16] = float(buf - p.min_sit < self.crit_thresh)
                if self.use_delay:
                    f[17] = float(self.reward.is_ncc(prev, buf))
            if self.use_delay:
                f[18] = self.delay_model.dat(prev) / self.delay_model.cfg.max_delay
        # post-append accumulator ratios (deadheads add no flying time, A-M3)
        fl = 0 if dh else leg.flying_time
        slot = 1 if (not dh or self.dh_slot) else 0
        if is_start:
            f[19] = leg.flying_time / p.max_duty_flying
            f[20] = 1.0 / p.max_legs_per_duty
            f[21] = leg.flying_time / p.max_duty_duration
            f[22] = 1.0 / p.max_duties_per_pairing
            f[23] = leg.flying_time / p.max_tafb
        elif ct == ConnType.LAYOVER:
            f[19] = fl / p.max_duty_flying
            f[20] = slot / p.max_legs_per_duty
            f[21] = leg.flying_time / p.max_duty_duration
            f[22] = (ps.duties + 1) / p.max_duties_per_pairing
            f[23] = (leg.arr_time - ps.first_dep) / p.max_tafb
        else:
            f[19] = (ps.duty_flying + fl) / p.max_duty_flying
            f[20] = (ps.duty_legs + slot) / p.max_legs_per_duty
            f[21] = (leg.arr_time - ps.duty_first_dep) / p.max_duty_duration
            f[22] = ps.duties / p.max_duties_per_pairing
            f[23] = (leg.arr_time - ps.first_dep) / p.max_tafb
        cap = self.credit_cap[base]
        credit = (self.dh_credit if dh else 1.0) * leg.flying_time / 60
        f[24] = 1.0 if math.isinf(cap) else \
            max(0.0, (cap - self.credit_used[base] - credit) / cap)
        day = duty_start_day(leg.dep_time)
        f[25] = self.avail_left[(base, day)] / max(1, self._eff_avail[(base, day)]) \
            if (base, day) in self.avail_left else 0.0
        f[26] = 0.0 if dh else self.reward.pref_score(leg.leg_id, base)
        f[27] = float(leg.arr_airport == base)
        f[28] = float(leg.arr_airport == base or self.reach.can_return(base, leg.leg_id))
        return f

    def _global_features(self) -> np.ndarray:
        g = np.zeros(N_GLOBAL_FEATURES, dtype=np.float32)
        n = max(1, len(self.inst.legs))
        g[0] = self.stats.covered / n
        g[1] = self._frontier / HORIZON_END
        if self.ps is not None:
            g[2] = 1.0
            g[3] = len(self.ps.leg_ids) / 16.0
            g[4] = self.ps.duties / self.params.max_duties_per_pairing
            g[5] = self.ps.tafb / self.params.max_tafb
        caps = [(self.credit_cap[b] - self.credit_used[b]) / self.credit_cap[b]
                for b in self.bases if not math.isinf(self.credit_cap[b])]
        g[6] = float(np.mean(caps)) if caps else 1.0
        g[7] = sum(self.avail_left.values()) / self._avail_total0
        g[8] = float(self.crew_class == "cabin")
        g[9] = len(self.uncovered) / n
        return g

    # ------------------------------------------------------------- reporting

    def _account(self, r: RewardBreakdown) -> None:
        self.stats.reward_total += r.total
        for k, v in r.as_dict().items():
            if k != "total":
                self.stats.reward_terms[k] = self.stats.reward_terms.get(k, 0.0) + v

    def _emit(self, kind: str, **kw) -> None:
        if not getattr(self, "record_events", True):
            return
        r = kw.pop("r", None)
        ev = {"step": self._step_no, "type": kind,
              "pairing": self.stats.pairings, **kw}
        if "conn" in ev:
            ev["conn"] = int(ev["conn"])
        if r is not None:
            ev["reward"] = r.as_dict()
        self.events.append(ev)

    def _episode_summary(self) -> dict:
        s = self.stats
        return {
            "instance": self.inst.name, "crew_class": self.crew_class,
            "coverage": s.coverage, "covered": s.covered, "n_legs": s.n_legs,
            "dead": s.dead, "pairings": s.pairings, "stranded": s.stranded,
            "short_connections": s.short_connections,
            "critical_connections": s.critical_connections, "nccs": s.nccs,
            "deadheads": s.deadheads,
            "reward_total": s.reward_total, "reward_terms": dict(s.reward_terms),
            "credit_used": {b: round(v, 2) for b, v in self.credit_used.items()},
            "credit_cap": {b: (None if math.isinf(v) else round(v, 2))
                           for b, v in self.credit_cap.items()},
        }
