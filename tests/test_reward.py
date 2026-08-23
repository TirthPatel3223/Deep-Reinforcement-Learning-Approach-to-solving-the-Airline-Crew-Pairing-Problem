"""Reward unit tests on hand-crafted mini-instances: every term fires exactly
when it should, including the use_delay_prediction ON/OFF paths (paper Eqs. 3-5,7)."""
import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from data.schemas import Airport, Instance, Leg, LegPreference
from env.crew_pairing_env import CrewPairingEnv
from env.masking import ConnType, ConstraintParams, apply_append, start_state
from env.reward import RewardComputer, employee_base_by_numbering

CFG_DIR = Path(__file__).resolve().parents[1] / "config"
P = ConstraintParams(min_turn=30, min_sit=45, max_sit=240, min_layover=600,
                     max_layover=1200, max_duty_flying=480, max_legs_per_duty=6,
                     max_duty_duration=840, max_duties_per_pairing=4,
                     min_tafb=0, max_tafb=5760)


def L(lid, dep, dep_t, arr, arr_t, day=1, num=0):
    return Leg(lid, day, num, dep, arr, dep_t, arr_t)


def mini_instance(preferences=()):
    airports = {
        "BASE1": Airport("BASE1", True, 4),
        "A": Airport("A", False, 0),
    }
    legs = {
        # out 12:00-13:00, back 14:00-15:00 (buffer 60 = SIT, I^f = 15)
        "LEG_01_0": L("LEG_01_0", "BASE1", 720, "A", 780),
        "LEG_01_1": L("LEG_01_1", "A", 840, "BASE1", 900, num=1),
    }
    return Instance("mini", airports, legs, None, None,
                    preferences=list(preferences))


@pytest.fixture
def reward_cfg():
    return yaml.safe_load((CFG_DIR / "reward.yaml").read_text())


class StubDelay:
    """Deterministic delay model: dat() = fixed minutes."""
    class cfg:
        max_delay = 90.0

    def __init__(self, minutes):
        self.minutes = minutes

    def dat(self, leg):
        return self.minutes


def rc(cfg, inst=None, delay=None, id_thr=0.0):
    return RewardComputer(cfg, inst or mini_instance(), P,
                          delay_model=delay, id_threshold=id_thr,
                          critical_buffer_threshold=15)


# ---------------------------------------------------------------- unit level

def test_coverage_and_pairing_cost_on_start(reward_cfg):
    inst = mini_instance()
    r = rc(reward_cfg, inst).on_start(inst.legs["LEG_01_0"], "BASE1")
    assert r.coverage == pytest.approx(1.0)
    assert r.cost == pytest.approx(-0.5)
    assert r.robustness == 0 and r.preference == 0


def test_short_connection_reward_off_path(reward_cfg):
    inst = mini_instance()
    prev = inst.legs["LEG_01_0"]
    short_leg = L("LEG_01_2", "A", 780 + 40, "BASE1", 880, num=2)  # buf 40 SHORT
    r = rc(reward_cfg, inst).on_append(prev, short_leg, ConnType.SHORT, "BASE1")
    assert r.robustness == pytest.approx(0.5)   # rho


def test_critical_connection_penalty_off_path(reward_cfg):
    inst = mini_instance()
    prev = inst.legs["LEG_01_0"]
    # buf 50 -> I^f = 5 < 15 -> critical
    crit = L("LEG_01_3", "A", 830, "BASE1", 930, num=3)
    r = rc(reward_cfg, inst).on_append(prev, crit, ConnType.SIT, "BASE1")
    assert r.robustness == pytest.approx(-0.5)
    # buf 60 -> I^f = 15, not < 15 -> clean
    ok = L("LEG_01_4", "A", 840, "BASE1", 940, num=4)
    r = rc(reward_cfg, inst).on_append(prev, ok, ConnType.SIT, "BASE1")
    assert r.robustness == 0.0


def test_layover_never_gets_robustness_terms(reward_cfg):
    inst = mini_instance()
    prev = inst.legs["LEG_01_0"]
    lay = L("LEG_02_0", "A", 780 + 700, "BASE1", 780 + 800, day=2)
    r = rc(reward_cfg, inst).on_append(prev, lay, ConnType.LAYOVER, "BASE1")
    assert r.robustness == 0.0


def test_ncc_penalty_on_path(reward_cfg):
    cfg = copy.deepcopy(reward_cfg)
    cfg["use_delay_prediction"] = True
    inst = mini_instance()
    prev = inst.legs["LEG_01_0"]
    # buf 60 -> I^f = 15; DAT 40, ID 10 -> NCC since 40-15=25 > 10
    comp = rc(cfg, inst, delay=StubDelay(40), id_thr=10.0)
    nxt = L("LEG_01_5", "A", 840, "BASE1", 940, num=5)
    r = comp.on_append(prev, nxt, ConnType.SIT, "BASE1")
    # paper Eq.(4): (DAT - I - ID)^2 = (40-15-10)^2 = 225, scaled by -0.002
    assert r.robustness == pytest.approx(-0.002 * 225)


def test_ncc_cfa_compensation_on_short(reward_cfg):
    cfg = copy.deepcopy(reward_cfg)
    cfg["use_delay_prediction"] = True
    inst = mini_instance()
    prev = inst.legs["LEG_01_0"]
    comp = rc(cfg, inst, delay=StubDelay(40), id_thr=10.0)
    # buf 40 (SHORT) -> I^f = -5; DAT-I = 45 > ID -> NCC, but CFA compensates (Eq.5)
    short = L("LEG_01_6", "A", 820, "BASE1", 920, num=6)
    r = comp.on_append(prev, short, ConnType.SHORT, "BASE1")
    assert r.robustness == pytest.approx(0.0)
    # with compensation disabled the penalty applies
    cfg2 = copy.deepcopy(cfg)
    cfg2["robustness"]["ncc_cfa_compensation"] = False
    comp2 = rc(cfg2, inst, delay=StubDelay(40), id_thr=10.0)
    r2 = comp2.on_append(prev, short, ConnType.SHORT, "BASE1")
    assert r2.robustness == pytest.approx(-0.002 * (40 - (-5) - 10) ** 2)


def test_non_ncc_short_still_rewarded_on_path(reward_cfg):
    cfg = copy.deepcopy(reward_cfg)
    cfg["use_delay_prediction"] = True
    inst = mini_instance()
    prev = inst.legs["LEG_01_0"]
    comp = rc(cfg, inst, delay=StubDelay(0), id_thr=10.0)   # no delay risk
    short = L("LEG_01_7", "A", 820, "BASE1", 920, num=7)
    r = comp.on_append(prev, short, ConnType.SHORT, "BASE1")
    assert r.robustness == pytest.approx(0.5)               # rho on non-NCC CFA


def test_preference_score_and_reward(reward_cfg):
    # 4 employees at BASE1 (numbered EMP001..EMP004); 2 prefer LEG_01_0
    prefs = [LegPreference("EMP001", ("LEG_01_0",)),
             LegPreference("EMP002", ("LEG_01_0",)),
             LegPreference("EMP003", ("LEG_01_1",))]
    inst = mini_instance(prefs)
    comp = rc(reward_cfg, inst)
    assert comp.pref_score("LEG_01_0", "BASE1") == pytest.approx(0.5)
    r = comp.on_start(inst.legs["LEG_01_0"], "BASE1")
    assert r.preference == pytest.approx(0.3 * 0.5)


def test_employee_numbering_convention():
    airports = {
        "BASE1": Airport("BASE1", True, 2),
        "X": Airport("X", False, 0),
        "BASE2": Airport("BASE2", True, 1),
    }
    inst = Instance("t", airports, {}, None, None)
    assert employee_base_by_numbering(inst) == {
        "EMP001": "BASE1", "EMP002": "BASE1", "EMP003": "BASE2"}


def test_close_excess_tafb_cost(reward_cfg):
    inst = mini_instance()
    ps = start_state(inst.legs["LEG_01_0"])
    leg2 = inst.legs["LEG_01_1"]
    apply_append(ps, leg2, ConnType.SIT)
    # TAFB 180 min, flying 120 -> 1h excess * -0.15
    r = rc(reward_cfg, inst).on_close(ps, total_flying=120)
    assert r.cost == pytest.approx(-0.15)


def test_deadhead_cost(reward_cfg):
    inst = mini_instance()
    comp = rc(reward_cfg, inst)
    leg = inst.legs["LEG_01_1"]   # 60-min leg
    r = comp.on_deadhead(leg)
    assert r.cost == pytest.approx(-0.4 * 1.0)   # deadhead_per_hour x 1 h
    assert r.coverage == 0 and r.robustness == 0 and r.preference == 0


def test_strand_and_terminal_penalties(reward_cfg):
    comp = rc(reward_cfg)
    assert comp.on_strand().penalty == pytest.approx(-8.0)
    assert comp.on_terminal(3).coverage == pytest.approx(-12.0)


def test_toggles_zero_terms(reward_cfg):
    cfg = copy.deepcopy(reward_cfg)
    for k in ("coverage", "cost", "robustness", "preferences"):
        cfg[k]["enabled"] = False
    inst = mini_instance([LegPreference("EMP001", ("LEG_01_0",))])
    comp = rc(cfg, inst)
    prev = inst.legs["LEG_01_0"]
    short = L("LEG_01_8", "A", 820, "BASE1", 920, num=8)
    assert comp.on_start(prev, "BASE1").total == 0.0
    assert comp.on_append(prev, short, ConnType.SHORT, "BASE1").total == 0.0
    assert comp.on_close(start_state(prev), 60).total == 0.0


def test_delay_on_requires_model(reward_cfg):
    cfg = copy.deepcopy(reward_cfg)
    cfg["use_delay_prediction"] = True
    with pytest.raises(ValueError):
        RewardComputer(cfg, mini_instance(), P)


# ------------------------------------------------------- end-to-end mini env

def test_env_known_optimal_episode(reward_cfg):
    """Two legs, one obvious optimal pairing; verify the exact episode return."""
    inst = mini_instance()
    cons = yaml.safe_load((CFG_DIR / "constraints.yaml").read_text())
    env = CrewPairingEnv(inst, cons, reward_cfg, "cockpit")
    obs = env.reset()
    # only start candidate = LEG_01_0
    assert obs["mask"][1] and not obs["mask"][0]
    obs, r1, done, _ = env.step(1)          # start: +1 coverage, -0.5 pairing
    assert r1 == pytest.approx(0.5) and not done
    # append LEG_01_1 (buf 60, I^f=15 -> not critical): +1 coverage
    assert obs["mask"][1]
    obs, r2, done, _ = env.step(1)
    assert r2 == pytest.approx(1.0) and not done
    # close: TAFB 180, flying 120 -> -0.15; then terminal with 0 uncovered
    assert obs["mask"][0]
    obs, r3, done, info = env.step(0)
    assert done
    assert r3 == pytest.approx(-0.15)
    ep = info["episode"]
    assert ep["coverage"] == 1.0 and ep["stranded"] == 0
    assert ep["reward_total"] == pytest.approx(0.5 + 1.0 - 0.15)
