"""Multi-objective reward composition (config/reward.yaml).

Robustness terms follow paper Eqs.(1)-(5),(7) (docs/paper_notes.md (c));
coverage / cost / preference terms are our documented additions. Every term is
flag-gated and weighted; step() returns a per-term breakdown for the dashboard
and the unit tests.
"""
from __future__ import annotations

from dataclasses import dataclass

from data.schemas import Instance, Leg

from .delay_risk import DelayRiskModel
from .masking import ConnType, ConstraintParams, PairingState


def employee_base_by_numbering(inst: Instance) -> dict[str, str]:
    """GERAD convention: employees are numbered sequentially over bases in
    listOfBases.csv file order (EmployeeLegPreferences.cpp)."""
    out: dict[str, str] = {}
    n = 0
    for ap in inst.airports.values():
        if ap.is_base:
            for _ in range(ap.nb_employees):
                n += 1
                out[f"EMP{n:03d}"] = ap.code
    return out


@dataclass
class RewardBreakdown:
    coverage: float = 0.0
    cost: float = 0.0
    robustness: float = 0.0
    preference: float = 0.0
    penalty: float = 0.0

    @property
    def total(self) -> float:
        return self.coverage + self.cost + self.robustness + self.preference + self.penalty

    def as_dict(self) -> dict[str, float]:
        return {"coverage": self.coverage, "cost": self.cost,
                "robustness": self.robustness, "preference": self.preference,
                "penalty": self.penalty, "total": self.total}


class RewardComputer:
    def __init__(self, cfg: dict, inst: Instance, params: ConstraintParams,
                 delay_model: DelayRiskModel | None = None,
                 id_threshold: float = 0.0,
                 critical_buffer_threshold: float = 15.0):
        self.cfg = cfg
        self.params = params
        self.delay_model = delay_model      # None unless use_delay_prediction
        self.id_threshold = id_threshold
        self.crit_thresh = critical_buffer_threshold
        self.use_delay = bool(cfg.get("use_delay_prediction", False))
        if self.use_delay and delay_model is None:
            raise ValueError("use_delay_prediction=ON requires a DelayRiskModel")
        # pref_score[(leg_id, base)] = fraction of the base's employees who prefer the leg
        emp_base = employee_base_by_numbering(inst)
        base_emp_count = {a.code: max(1, a.nb_employees)
                          for a in inst.airports.values() if a.is_base}
        counts: dict[tuple[str, str], int] = {}
        for pref in inst.preferences:
            b = emp_base.get(pref.employee)
            if b is None:
                continue
            for lid in pref.leg_ids:
                counts[(lid, b)] = counts.get((lid, b), 0) + 1
        self._pref = {k: v / base_emp_count[k[1]] for k, v in counts.items()}

    # ---------- term helpers ----------

    def pref_score(self, leg_id: str, base: str) -> float:
        return self._pref.get((leg_id, base), 0.0)

    def is_ncc(self, prev_leg: Leg, buf: int) -> bool:
        """Paper §3.3: DAT_i − I^f_ij > ID, with I^f = buf − s_min (Eq. 2)."""
        if not self.use_delay:
            return False
        i_f = buf - self.params.min_sit
        return self.delay_model.dat(prev_leg) - i_f > self.id_threshold

    def ncc_penalty(self, prev_leg: Leg, buf: int) -> float:
        """Paper Eq.(4): p^f = (DAT − I − ID)^2, scaled to reward units."""
        i_f = buf - self.params.min_sit
        excess = self.delay_model.dat(prev_leg) - i_f - self.id_threshold
        return self.cfg["robustness"]["ncc_scale"] * (excess ** 2)

    # ---------- events ----------

    def on_start(self, leg: Leg, base: str) -> RewardBreakdown:
        r = RewardBreakdown()
        c = self.cfg
        if c["coverage"]["enabled"]:
            r.coverage += c["coverage"]["per_leg"]
        if c["cost"]["enabled"]:
            r.cost += c["cost"]["per_pairing"]
        if c["preferences"]["enabled"]:
            r.preference += c["preferences"]["per_preferred_leg"] * self.pref_score(leg.leg_id, base)
        return r

    def on_append(self, prev_leg: Leg, leg: Leg, ct: ConnType, base: str) -> RewardBreakdown:
        r = RewardBreakdown()
        c = self.cfg
        if c["coverage"]["enabled"]:
            r.coverage += c["coverage"]["per_leg"]
        if c["preferences"]["enabled"]:
            r.preference += c["preferences"]["per_preferred_leg"] * self.pref_score(leg.leg_id, base)
        if c["robustness"]["enabled"] and ct != ConnType.LAYOVER:
            rb = c["robustness"]
            buf = leg.dep_time - prev_leg.arr_time
            if self.use_delay:
                if self.is_ncc(prev_leg, buf):
                    pen = self.ncc_penalty(prev_leg, buf)
                    if ct == ConnType.SHORT and rb["ncc_cfa_compensation"]:
                        pen = 0.0   # paper Eq.(5): rho_ij = p^f_ij cancels the penalty
                    r.robustness += pen
                elif ct == ConnType.SHORT:
                    r.robustness += rb["short_connection"]   # rho on non-NCC CFA
            else:
                if ct == ConnType.SHORT:
                    r.robustness += rb["short_connection"]
                elif buf - self.params.min_sit < self.crit_thresh:
                    r.robustness += rb["critical_connection"]  # static critical (A-R2)
        return r

    def on_deadhead(self, leg: Leg) -> RewardBreakdown:
        """Deadhead cost: crew is paid (1/2 credit) while producing no coverage.
        No coverage, robustness or preference terms apply (A-M3)."""
        r = RewardBreakdown()
        c = self.cfg
        if c["cost"]["enabled"]:
            r.cost += c["cost"].get("deadhead_per_hour", 0.0) * leg.flying_time / 60.0
        return r

    def on_close(self, ps: PairingState, total_flying: int) -> RewardBreakdown:
        r = RewardBreakdown()
        c = self.cfg
        if c["cost"]["enabled"]:
            excess_h = max(0, ps.tafb - total_flying) / 60.0
            r.cost += c["cost"]["excess_tafb_per_hour"] * excess_h
        return r

    def on_strand(self) -> RewardBreakdown:
        r = RewardBreakdown()
        r.penalty += self.cfg["penalties"]["strand"]
        return r

    def on_terminal(self, n_uncovered: int) -> RewardBreakdown:
        r = RewardBreakdown()
        if self.cfg["coverage"]["enabled"]:
            r.coverage += self.cfg["coverage"]["terminal_uncovered"] * n_uncovered
        return r
