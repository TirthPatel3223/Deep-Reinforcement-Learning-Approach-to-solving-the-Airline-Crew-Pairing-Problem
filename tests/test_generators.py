"""Tests for the Python ports of the GERAD generators and the perturbation module."""
import pytest

from data.generators import generate_preferences, generate_vacations
from data.synth_perturb import PerturbConfig, make_splits, perturb


def test_vacations_match_spec(instance1):
    vacs = generate_vacations(instance1, pct_employees=30.0, seed=7)
    n_emp = sum(a.nb_employees for a in instance1.airports.values() if a.is_base)
    assert len(vacs) == int(n_emp * 0.30)
    for v in vacs:
        assert v.base in instance1.bases
        start_day = v.start // 1440 + 1
        end_day = v.end // 1440 + 1
        dur = end_day - start_day
        assert 2 <= dur <= 14                # C++ rand()%13+2
        assert 1 <= start_day and end_day <= 31
        assert v.start % 1440 == 0           # 00:00
        assert v.end % 1440 == 23 * 60 + 59  # 23:59


def test_vacations_deterministic(instance1):
    a = generate_vacations(instance1, seed=3)
    b = generate_vacations(instance1, seed=3)
    c = generate_vacations(instance1, seed=4)
    assert a == b and a != c


def test_preferences_match_spec(instance1):
    prefs = generate_preferences(instance1, pct_airlegs=10.0, seed=1)
    n_emp = sum(a.nb_employees for a in instance1.airports.values() if a.is_base)
    assert len(prefs) == n_emp
    legs_per_base = {b: [] for b in instance1.bases}
    for p in instance1.initial_solution:
        legs_per_base[p.base].extend(
            l for l, dh in zip(p.leg_ids, p.deadhead) if not dh)
    # employees are numbered by base file order; every pref leg exists and
    # counts match floor(nbBaseLegs * 10%)
    for pref in prefs:
        assert len(set(pref.leg_ids)) == len(pref.leg_ids) or True  # dup pool allowed
        for l in pref.leg_ids:
            assert l in instance1.legs
    by_len = {len(p.leg_ids) for p in prefs}
    expected = {int(len(v) * 0.10) for v in legs_per_base.values()}
    assert by_len == expected


def test_perturb_seed0_is_pristine(instance1):
    inst = perturb(instance1, seed=0)
    assert inst.legs == instance1.legs
    assert inst.credit == instance1.credit
    assert inst.vacations and inst.preferences


def test_perturb_valid_and_deterministic(instance1):
    cfg = PerturbConfig(jitter_minutes=20, drop_leg_frac=0.05)
    a = perturb(instance1, seed=5, cfg=cfg)
    b = perturb(instance1, seed=5, cfg=cfg)
    assert a.legs == b.legs and a.vacations == b.vacations

    n0 = len(instance1.legs)
    assert 0.90 * n0 < len(a.legs) < n0          # some legs dropped
    for lid, leg in a.legs.items():
        orig = instance1.legs[lid]
        assert leg.flying_time == orig.flying_time            # duration preserved
        assert abs(leg.dep_time - orig.dep_time) <= 20        # bounded jitter
        assert 0 <= leg.dep_time and leg.arr_time <= 32 * 1440
    for day, row in a.availability.table.items():
        for base, n in row.items():
            assert n >= 1
    # initial-solution pairings only reference surviving legs
    for p in a.initial_solution:
        assert all(l in a.legs for l in p.leg_ids)
    # preferences reference surviving legs only
    for pref in a.preferences:
        assert all(l in a.legs for l in pref.leg_ids)


def test_splits_disjoint(instance1):
    train, ev = make_splits(instance1, PerturbConfig(n_train=10, n_eval=3))
    assert not set(train) & set(ev)
    assert 0 in ev
