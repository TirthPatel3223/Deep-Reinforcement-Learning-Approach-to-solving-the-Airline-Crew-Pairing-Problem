"""Flag-gated delay-risk proxy (replaces the paper's STGCN, Appendix B).

The paper predicts each flight's arrival delay DAT_i with a spatiotemporal
graph-convolutional network trained on proprietary VariFlight data. We have no
delay data, so when `use_delay_prediction: true` we substitute a simplified
parametric proxy (assumption A-R3, LOW confidence — a stand-in for a real
predictor, trivially replaceable by one):

    DAT_i = base_delay
          + w_congestion * congestion(arr_airport, arr_hour)   # schedule density
          + w_peak      * peak(dep_hour)                        # rush-hour bump
          + w_duration  * flying_hours                          # exposure

congestion is the instance's own arrivals-per-(airport, hour-of-day), max-normalized;
peak is a morning/evening bump. Deterministic per instance.

The NCC threshold ID is the P95 of (DAT_i − I_ij) over all statically feasible
crew connections of the instance (paper §3.3, HIGH).
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from data.schemas import Instance, Leg

from .masking import ConstraintParams


@dataclass(frozen=True)
class DelayRiskConfig:
    base_delay: float = 5.0       # minutes
    w_congestion: float = 20.0
    w_peak: float = 10.0
    w_duration: float = 2.0       # per flying hour
    max_delay: float = 90.0


def _peak(hour: float) -> float:
    """Smooth bump around 08:00 and 18:00 local."""
    return max(math.exp(-((hour - 8) ** 2) / 8), math.exp(-((hour - 18) ** 2) / 8))


class DelayRiskModel:
    def __init__(self, inst: Instance, cfg: DelayRiskConfig = DelayRiskConfig()):
        self.cfg = cfg
        counts: dict[tuple[str, int], int] = {}
        for leg in inst.legs.values():
            key = (leg.arr_airport, (leg.arr_time // 60) % 24)
            counts[key] = counts.get(key, 0) + 1
        self._max = max(counts.values()) if counts else 1
        self._counts = counts

    def congestion(self, airport: str, hour: int) -> float:
        return self._counts.get((airport, hour % 24), 0) / self._max

    def dat(self, leg: Leg) -> float:
        """Predicted arrival delay of `leg` in minutes."""
        c = self.cfg
        arr_hour = (leg.arr_time // 60) % 24
        dep_hour = ((leg.dep_time // 60) % 24) + (leg.dep_time % 60) / 60
        val = (c.base_delay
               + c.w_congestion * self.congestion(leg.arr_airport, arr_hour)
               + c.w_peak * _peak(dep_hour)
               + c.w_duration * leg.flying_time / 60)
        return min(val, c.max_delay)


def compute_id_threshold(inst: Instance, model: DelayRiskModel,
                         p: ConstraintParams, percentile: float = 95.0) -> float:
    """ID = P{percentile} of (DAT_i − I^f_ij) over all statically feasible crew
    connections (i,j) of the instance; I^f_ij = DT_j − AT_i − s_min (paper Eq. 2)."""
    by_dep: dict[str, list[tuple[int, str]]] = {}
    for l in inst.legs.values():
        by_dep.setdefault(l.dep_airport, []).append((l.dep_time, l.leg_id))
    for v in by_dep.values():
        v.sort()
    devs: list[float] = []
    for i in inst.legs.values():
        cands = by_dep.get(i.arr_airport, [])
        lo = bisect.bisect_left(cands, (i.arr_time + p.min_turn, ""))
        hi = bisect.bisect_right(cands, (i.arr_time + p.max_layover, "￿"))
        dat_i = model.dat(i)
        for k in range(lo, hi):
            dep_t, _ = cands[k]
            buf = dep_t - i.arr_time
            if p.min_turn <= buf <= p.max_sit or p.min_layover <= buf <= p.max_layover:
                devs.append(dat_i - (buf - p.min_sit))
    if not devs:
        return 0.0
    devs.sort()
    idx = min(len(devs) - 1, int(len(devs) * percentile / 100))
    return devs[idx]
