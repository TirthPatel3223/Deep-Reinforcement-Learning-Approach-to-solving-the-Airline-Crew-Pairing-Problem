"""Schema tests for the GERAD data contract (spec §2-§4) against synthetic files
that match the documented formats exactly, plus smoke checks on real instance1."""
from pathlib import Path

import pytest

from data.loader import (
    load_availability,
    load_bases,
    load_credit,
    load_day,
    load_initial_solution,
    load_instance,
    load_preferences,
    load_vacations,
    strip_leg_ref,
)
from data.schemas import SchemaError, to_horizon_minutes


def w(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8")
    return p


BASES = "airport , status , nbEmployees\nBASE1 , 1 , 7\nAIR1 , 0 , 0\nBASE2 , 1 , 20\n"


def test_bases_ok(tmp_path):
    airports = load_bases(w(tmp_path / "listOfBases.csv", BASES))
    assert [a for a in airports if airports[a].is_base] == ["BASE1", "BASE2"]
    assert airports["BASE2"].nb_employees == 20


def test_bases_bad_status(tmp_path):
    with pytest.raises(SchemaError, match="status"):
        load_bases(w(tmp_path / "b.csv",
                     "airport , status , nbEmployees\nBASE1 , 2 , 7\n"))


def test_bases_bad_header(tmp_path):
    with pytest.raises(SchemaError, match="header"):
        load_bases(w(tmp_path / "b.csv", "airport , stat , emp\nBASE1 , 1 , 7\n"))


DAY1 = ("#leg_nb , airport_dep , date_dep , hour_dep , airport_arr , date_arr , hour_arr\n"
        "LEG_01_0 , BASE1 , 2000-01-01 , 12:00 , AIR1 , 2000-01-01 , 13:13\n"
        "LEG_01_2 , AIR1 , 2000-01-01 , 23:30 , BASE2 , 2000-01-02 , 00:45\n")


def _airports(tmp_path):
    return load_bases(w(tmp_path / "listOfBases.csv", BASES))


def test_day_ok(tmp_path):
    legs = load_day(w(tmp_path / "day_1.csv", DAY1), 1, _airports(tmp_path))
    assert [l.leg_id for l in legs] == ["LEG_01_0", "LEG_01_2"]
    assert legs[0].dep_time == 12 * 60 and legs[0].flying_time == 73
    # overnight arrival crosses into day 2
    assert legs[1].arr_time == 24 * 60 + 45


def test_day_rejects_wrong_day(tmp_path):
    with pytest.raises(SchemaError, match="day_2"):
        load_day(w(tmp_path / "day_2.csv", DAY1), 2, _airports(tmp_path))


def test_day_rejects_unknown_airport(tmp_path):
    bad = DAY1.replace("AIR1", "NOPE")
    with pytest.raises(SchemaError, match="unknown airport"):
        load_day(w(tmp_path / "day_1.csv", bad), 1, _airports(tmp_path))


def test_day_rejects_nonpositive_duration(tmp_path):
    bad = DAY1.replace("2000-01-01 , 13:13", "2000-01-01 , 12:00")
    with pytest.raises(SchemaError, match="arrival"):
        load_day(w(tmp_path / "day_1.csv", bad), 1, _airports(tmp_path))


CREDIT = ('" slack added : 3%"\n\n'
          "base , BASE1 , BASE2\n"
          '"30%70%" , 326.905 , 1279.35\n')


def test_credit_ok(tmp_path):
    c = load_credit(w(tmp_path / "c.csv", CREDIT), ["BASE1", "BASE2"])
    assert c.slack_pct == 3.0
    assert c.max_credit_hours == {"BASE1": 326.905, "BASE2": 1279.35}


def test_credit_base_mismatch(tmp_path):
    with pytest.raises(SchemaError, match="bases"):
        load_credit(w(tmp_path / "c.csv", CREDIT), ["BASE1", "BASE3"])


AVAIL = ('"Number of crews available at each base for each day of the period. 9.2% slack added."\n\n'
         "base , BASE1 , BASE2\n"
         + "".join(f"Day{d} , 4 , 6\n" for d in range(1, 32)))


def test_availability_ok(tmp_path):
    a = load_availability(w(tmp_path / "a.csv", AVAIL), ["BASE1", "BASE2"])
    assert a.slack_pct == 9.2
    assert a.table[31] == {"BASE1": 4, "BASE2": 6}


def test_availability_missing_day(tmp_path):
    trunc = "\n".join(AVAIL.splitlines()[:-1]) + "\n"
    with pytest.raises(SchemaError, match="days present"):
        load_availability(w(tmp_path / "a.csv", trunc), ["BASE1", "BASE2"])


INIT = ("Solution = {\n\n"
        "Pairing 1 : Base BASE2 : LEG_29_1 , LEG_30_11;\n\n"
        "Pairing 2 : Base BASE1 : TDH_LEG_28_7 , LEG_28_15 , TDH_AGR_29_29;\n\n"
        "};\n")


def test_initial_solution_ok(tmp_path):
    ps = load_initial_solution(w(tmp_path / "i.in", INIT))
    assert ps[0].base == "BASE2" and ps[0].leg_ids == ("LEG_29_1", "LEG_30_11")
    assert ps[1].deadhead == (True, False, True)
    assert ps[1].leg_ids[2] == "LEG_29_29"  # TDH_AGR_ wraps a leg reference


def test_initial_solution_unknown_leg(tmp_path):
    with pytest.raises(SchemaError, match="unknown leg"):
        load_initial_solution(w(tmp_path / "i.in", INIT), known_legs={"LEG_29_1"})


def test_strip_leg_ref():
    assert strip_leg_ref("PAL_LEG_08_22") == ("LEG_08_22", False)
    assert strip_leg_ref("TDH_LEG_28_7") == ("LEG_28_7", True)
    assert strip_leg_ref("TDH_AGR_03_19") == ("LEG_03_19", True)
    assert strip_leg_ref("LEG_01_0 ;") == ("LEG_01_0", False)


VAC = ("employee , base , vacationName , startDate , startHour , endDate , endHour\n"
       "EMP001 , BASE1 , Vacation_001 , 2000-01-05 , 00:00 , 2000-01-09 , 23:59\n")


def test_vacations_ok(tmp_path):
    v = load_vacations(w(tmp_path / "v.csv", VAC))[0]
    assert v.base == "BASE1"
    assert v.start == 4 * 1440 and v.end == 8 * 1440 + 23 * 60 + 59


PREF = ("employee , legs\n"
        "EMP001 , LEG_01_0 , LEG_02_5\n"
        "EMP002 , LEG_03_1\n")


def test_preferences_ok(tmp_path):
    ps = load_preferences(w(tmp_path / "p.csv", PREF))
    assert ps[0].leg_ids == ("LEG_01_0", "LEG_02_5")


def test_preferences_unknown_leg(tmp_path):
    with pytest.raises(SchemaError, match="unknown leg"):
        load_preferences(w(tmp_path / "p.csv", PREF), known_legs={"LEG_01_0"})


def test_to_horizon_minutes():
    assert to_horizon_minutes("2000-01-01", "00:00") == 0
    assert to_horizon_minutes("2000-01-31", "23:59") == 30 * 1440 + 1439
    assert to_horizon_minutes("2000-02-01", "00:22") == 31 * 1440 + 22  # red-eye overflow


# ---------- real data smoke checks ----------

def test_instance1_loads(instance1):
    inst = instance1
    assert inst.bases == ["BASE1", "BASE2", "BASE3"]
    assert len(inst.legs) == 1013
    assert inst.credit and set(inst.credit.max_credit_hours) == set(inst.bases)
    assert inst.availability and sorted(inst.availability.table) == list(range(1, 32))
    assert len(inst.initial_solution) == 172
    assert inst.employee_base  # from solution_0
    # every initial-solution leg resolves and pairing legs are time-ordered
    for p in inst.initial_solution:
        times = [inst.legs[l].dep_time for l in p.leg_ids]
        assert times == sorted(times), f"pairing {p.pairing_id} not time-ordered"
