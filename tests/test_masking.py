"""Unit tests for connection classification and duty/pairing legality (§5 rules)."""
import pytest

from data.schemas import Leg
from env.masking import (ConnType, ConstraintParams, ReturnReachability,
                         apply_append, can_close, check_append, start_state)

P = ConstraintParams(min_turn=30, min_sit=30, max_sit=240, min_layover=600,
                     max_layover=1200, max_duty_flying=480, max_legs_per_duty=6,
                     max_duty_duration=840, max_duties_per_pairing=4,
                     min_tafb=0, max_tafb=5760)
# min_sit == min_turn here would make SHORT empty; use a variant with a gap
P_SHORT = ConstraintParams(min_turn=30, min_sit=45, max_sit=240, min_layover=600,
                           max_layover=1200, max_duty_flying=480, max_legs_per_duty=6,
                           max_duty_duration=840, max_duties_per_pairing=4,
                           min_tafb=0, max_tafb=5760)


def L(lid, dep, dep_t, arr, arr_t, day=1, num=0):
    return Leg(lid, day, num, dep, arr, dep_t, arr_t)


def next_leg(buf, dep="B", arr="C", dur=60, prev_arr=600):
    return L("LEG_01_1", dep, prev_arr + buf, arr, prev_arr + buf + dur)


@pytest.fixture
def ps():
    return start_state(L("LEG_01_0", "BASE1", 480, "B", 600))


@pytest.mark.parametrize("buf,expected", [
    (29, ConnType.INFEASIBLE),   # below min turn
    (30, ConnType.SHORT),        # [min_turn, min_sit)
    (44, ConnType.SHORT),
    (45, ConnType.SIT),          # [min_sit, max_sit]
    (240, ConnType.SIT),
    (241, ConnType.INFEASIBLE),  # dead zone (max_sit, min_layover)
    (599, ConnType.INFEASIBLE),
    (600, ConnType.LAYOVER),     # [min_layover, max_layover]
    (1200, ConnType.LAYOVER),
    (1201, ConnType.INFEASIBLE), # beyond max layover
])
def test_buffer_windows(ps, buf, expected):
    assert check_append(ps, next_leg(buf), P_SHORT) == expected


def test_space_continuity(ps):
    assert check_append(ps, next_leg(60, dep="ELSEWHERE"), P) == ConnType.INFEASIBLE


def test_duty_flying_limit(ps):
    # ps has 120 min flying; cap 480 -> a 361-min leg breaches it
    leg = next_leg(60, dur=361)
    assert check_append(ps, leg, P) == ConnType.INFEASIBLE
    assert check_append(ps, next_leg(60, dur=360), P) == ConnType.SIT


def test_legs_per_duty_limit(ps):
    p = ConstraintParams(**{**P.__dict__, "max_legs_per_duty": 1})
    assert check_append(ps, next_leg(60), p) == ConnType.INFEASIBLE


def test_duty_duration_limit(ps):
    # duty started at 480; leg arriving after 480+840 breaches lambda_max
    leg = next_leg(240, dur=1081 - 240 - 120)  # arr = 600+240+721 = 1561 > 1320
    assert leg.arr_time - 480 > 840
    assert check_append(ps, leg, P) == ConnType.INFEASIBLE


def test_layover_resets_duty(ps):
    leg = next_leg(600, dur=120)
    ct = check_append(ps, leg, P)
    assert ct == ConnType.LAYOVER
    apply_append(ps, leg, ct)
    assert ps.duties == 2 and ps.duty_legs == 1 and ps.duty_flying == 120


def test_max_duties_per_pairing(ps):
    p = ConstraintParams(**{**P.__dict__, "max_duties_per_pairing": 1})
    assert check_append(ps, next_leg(600), p) == ConnType.INFEASIBLE


def test_tafb_limit(ps):
    p = ConstraintParams(**{**P.__dict__, "max_tafb": 200})
    # arr at 600+60+60=720, tafb=240 > 200
    assert check_append(ps, next_leg(60), p) == ConnType.INFEASIBLE


def test_close_requires_base_and_min_tafb(ps):
    assert not can_close(ps, P)          # at B, not BASE1
    leg = next_leg(60, arr="BASE1")
    apply_append(ps, leg, check_append(ps, leg, P))
    assert can_close(ps, P)
    p = ConstraintParams(**{**P.__dict__, "min_tafb": 100000})
    assert not can_close(ps, p)          # eta_min not reached (A40)


def test_deadhead_excluded_from_duty_flying(ps):
    # 361-min leg breaches the 480-min flying cap when operated...
    leg = next_leg(60, dur=361)
    assert check_append(ps, leg, P) == ConnType.INFEASIBLE
    # ...but is legal as a deadhead (no flying-time contribution, A-M3)
    assert check_append(ps, leg, P, deadhead=True) == ConnType.SIT


def test_deadhead_counts_leg_slot_per_config(ps):
    p1 = ConstraintParams(**{**P.__dict__, "max_legs_per_duty": 1})
    leg = next_leg(60)
    assert check_append(ps, leg, p1, deadhead=True) == ConnType.INFEASIBLE
    assert check_append(ps, leg, p1, deadhead=True,
                        count_dh_in_legs=False) == ConnType.SIT


def test_deadhead_apply_updates_counters(ps):
    leg = next_leg(60)
    apply_append(ps, leg, ConnType.SIT, deadhead=True)
    assert ps.dh_count == 1 and ps.operated == 1
    assert ps.duty_flying == 120        # unchanged: only the start leg's 120
    assert ps.duty_legs == 2            # slot counted by default
    assert ps.deadhead_flags == [False, True]


def test_all_deadhead_pairing_cannot_close():
    leg = L("LEG_01_0", "BASE1", 480, "B", 600)
    ps = start_state(leg)
    ps.operated = 0                     # simulate a hypothetical dh-only pairing
    back = next_leg(60, arr="BASE1")
    apply_append(ps, back, ConnType.SIT, deadhead=True)
    assert not can_close(ps, P)         # A-M3: needs >= 1 operated leg


def test_return_reachability():
    from data.schemas import Airport, Instance
    airports = {c: Airport(c, c.startswith("BASE"), 5 if c.startswith("BASE") else 0)
                for c in ["BASE1", "X", "Y"]}
    legs = {
        "LEG_01_0": L("LEG_01_0", "BASE1", 480, "X", 540),
        "LEG_01_1": L("LEG_01_1", "X", 600, "BASE1", 660, num=1),   # returns
        "LEG_01_2": L("LEG_01_2", "X", 600, "Y", 660, num=2),       # strands at Y
    }
    inst = Instance("t", airports, legs, None, None)
    rr = ReturnReachability(inst, P)
    assert rr.can_return("BASE1", "LEG_01_0")    # via LEG_01_1
    assert rr.can_return("BASE1", "LEG_01_1")    # arrives at base
    assert not rr.can_return("BASE1", "LEG_01_2")  # Y is a dead end


def test_return_reachability_max_hops_bounds_long_chains():
    """A chain reachable only via many hops must be rejected once bounded,
    even though every individual connection is legal (regression test for the
    deadhead stranding bug: unbounded reachability made 'can get home' true
    almost everywhere once any leg could be deadhead-ridden)."""
    from data.schemas import Airport, Instance
    codes = ["BASE1"] + [f"X{i}" for i in range(6)]
    airports = {c: Airport(c, c == "BASE1", 5 if c == "BASE1" else 0) for c in codes}
    legs = {}
    t = 480
    # BASE1 -> X0 -> X1 -> X2 -> X3 -> X4 -> X5 -> BASE1 (6 hops to get home)
    chain = ["BASE1", "X0", "X1", "X2", "X3", "X4", "X5", "BASE1"]
    for i, (a, b) in enumerate(zip(chain, chain[1:])):
        legs[f"LEG_01_{i}"] = L(f"LEG_01_{i}", a, t, b, t + 60, num=i)
        t += 120  # 60min buffer between hops, well within SIT window
    inst = Instance("t", airports, legs, None, None)

    unbounded = ReturnReachability(inst, P)
    assert unbounded.can_return("BASE1", "LEG_01_0")   # unbounded finds it

    bounded = ReturnReachability(inst, P, max_hops=3)
    assert not bounded.can_return("BASE1", "LEG_01_0")  # needs 7 hops, budget is 3
    assert bounded.can_return("BASE1", "LEG_01_6")       # last leg: 1 hop, within budget
