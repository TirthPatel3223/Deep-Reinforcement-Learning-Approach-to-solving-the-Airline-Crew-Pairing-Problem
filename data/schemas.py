"""Typed schemas for the GERAD/Quesnel crew-pairing instance files.

All time fields are minutes since 2000-01-01 00:00 ("horizon minutes") so that the
31-day horizon is a single monotone axis. Source formats: Quesnel, Kasirzadeh,
Soumis, "Description of Data Sets and Generators", GERAD, June 2014.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

HORIZON_EPOCH = datetime(2000, 1, 1)
HORIZON_DAYS = 31


class SchemaError(ValueError):
    """Raised when an input file does not match the documented schema."""


def to_horizon_minutes(date_str: str, time_str: str) -> int:
    dt = datetime.strptime(f"{date_str.strip()} {time_str.strip()}", "%Y-%m-%d %H:%M")
    delta = dt - HORIZON_EPOCH
    return int(delta.total_seconds() // 60)


@dataclass(frozen=True)
class Airport:
    code: str
    is_base: bool
    nb_employees: int


@dataclass(frozen=True)
class Leg:
    leg_id: str          # e.g. "LEG_01_0"
    day: int             # 1..31, parsed from the id
    number: int          # flight number within the day
    dep_airport: str
    arr_airport: str
    dep_time: int        # horizon minutes
    arr_time: int        # horizon minutes

    @property
    def flying_time(self) -> int:
        return self.arr_time - self.dep_time


@dataclass(frozen=True)
class CreditConstraint:
    slack_pct: float | None                       # None if not stated (instances 4-7)
    distribution_label: str                       # active scenario, e.g. "initial"
    max_credit_hours: dict[str, float]            # active scenario: base -> cap (hours)
    scenarios: dict[str, dict[str, float]] | None = None  # all rows, if multi-scenario file


@dataclass(frozen=True)
class CrewAvailability:
    slack_pct: float
    bases: tuple[str, ...]
    table: dict[int, dict[str, int]]  # day (1..31) -> base -> crews available


@dataclass(frozen=True)
class Pairing:
    """A pairing from initialSolution.in: ordered legs, some flown as deadheads."""
    pairing_id: int
    base: str
    leg_ids: tuple[str, ...]         # bare leg ids (prefixes stripped)
    deadhead: tuple[bool, ...]       # parallel to leg_ids; True if TDH_ prefixed


@dataclass(frozen=True)
class Vacation:
    employee: str
    base: str
    name: str
    start: int   # horizon minutes (inclusive)
    end: int     # horizon minutes (inclusive)


@dataclass(frozen=True)
class LegPreference:
    employee: str
    leg_ids: tuple[str, ...]


@dataclass
class Instance:
    """One 31-day crew-pairing problem."""
    name: str
    airports: dict[str, Airport]
    legs: dict[str, Leg]                       # leg_id -> Leg
    credit: CreditConstraint | None
    availability: CrewAvailability | None
    initial_solution: list[Pairing] = field(default_factory=list)
    vacations: list[Vacation] = field(default_factory=list)
    preferences: list[LegPreference] = field(default_factory=list)
    employee_base: dict[str, str] = field(default_factory=dict)  # from vacations/solution_0

    @property
    def bases(self) -> list[str]:
        return [a.code for a in self.airports.values() if a.is_base]

    def legs_sorted(self) -> list[Leg]:
        return sorted(self.legs.values(), key=lambda l: (l.dep_time, l.leg_id))
