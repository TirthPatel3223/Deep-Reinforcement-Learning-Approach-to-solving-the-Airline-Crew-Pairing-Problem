"""Fail-loud loader for GERAD/Quesnel crew-pairing instances.

Every parser validates the documented schema (spec sections cited per function)
and raises SchemaError with file+line context on any mismatch. Known deviations
of the shipped data from the spec are handled explicitly and documented in
docs/assumptions.md (A-D1..A-D8).
"""
from __future__ import annotations

import re
from pathlib import Path

from .schemas import (
    Airport,
    CreditConstraint,
    CrewAvailability,
    Instance,
    Leg,
    LegPreference,
    Pairing,
    SchemaError,
    Vacation,
    to_horizon_minutes,
)

LEG_ID_RE = re.compile(r"^LEG_(\d{2})_(\d+)$")
# solution files wrap leg ids with activity prefixes (A-D5)
LEG_REF_RE = re.compile(r"^(?:PAL_|TDH_|TDH_AGR_|TDH_LEG_|AGR_)*?(LEG_\d{2}_\d+|AGR_\d{2}_\d+)$")


def _rows(path: Path, *, skip_comment: bool = True) -> list[tuple[int, list[str]]]:
    """CSV rows as (lineno, cells) with whitespace stripped; blank lines skipped."""
    if not path.exists():
        raise SchemaError(f"{path}: file not found")
    out = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if skip_comment and line.startswith("#"):
            line = line.lstrip("#").strip()
        out.append((i, [c.strip() for c in line.split(",")]))
    return out


def load_bases(path: Path) -> dict[str, Airport]:
    """listOfBases.csv — spec §2.2: airport, status, nbEmployees."""
    rows = _rows(path)
    header = [h.lower() for h in rows[0][1]]
    # instances 1-3 use 'status', instances 4-7 use 'isBase' (A-D10)
    if header not in (["airport", "status", "nbemployees"],
                      ["airport", "isbase", "nbemployees"]):
        raise SchemaError(f"{path}:1: bad header {header!r}")
    airports: dict[str, Airport] = {}
    for lineno, cells in rows[1:]:
        if len(cells) != 3:
            raise SchemaError(f"{path}:{lineno}: expected 3 fields, got {len(cells)}")
        code, status, nb = cells
        if status not in ("0", "1"):
            raise SchemaError(f"{path}:{lineno}: status must be 0/1, got {status!r}")
        if code in airports:
            raise SchemaError(f"{path}:{lineno}: duplicate airport {code}")
        airports[code] = Airport(code, status == "1", int(nb))
    if not any(a.is_base for a in airports.values()):
        raise SchemaError(f"{path}: no base airports (status=1) found")
    return airports


def load_day(path: Path, day: int, airports: dict[str, Airport]) -> list[Leg]:
    """day_x.csv — spec §2.3. Header may be '#'-prefixed (A-D2)."""
    rows = _rows(path)
    header = [h.lower() for h in rows[0][1]]
    expected = ["leg_nb", "airport_dep", "date_dep", "hour_dep",
                "airport_arr", "date_arr", "hour_arr"]
    if header != expected:
        raise SchemaError(f"{path}:1: bad header {header!r}")
    legs: list[Leg] = []
    for lineno, cells in rows[1:]:
        if len(cells) != 7:
            raise SchemaError(f"{path}:{lineno}: expected 7 fields, got {len(cells)}")
        leg_id, dep_air, dep_date, dep_hour, arr_air, arr_date, arr_hour = cells
        m = LEG_ID_RE.match(leg_id)
        if not m:
            raise SchemaError(f"{path}:{lineno}: bad leg id {leg_id!r}")
        if int(m.group(1)) != day:
            raise SchemaError(f"{path}:{lineno}: leg {leg_id} in day_{day} file")
        for ap in (dep_air, arr_air):
            if ap not in airports:
                raise SchemaError(f"{path}:{lineno}: unknown airport {ap!r}")
        dep_t = to_horizon_minutes(dep_date, dep_hour)
        arr_t = to_horizon_minutes(arr_date, arr_hour)
        if arr_t <= dep_t:
            raise SchemaError(f"{path}:{lineno}: arrival not after departure ({leg_id})")
        legs.append(Leg(leg_id, day, int(m.group(2)), dep_air, arr_air, dep_t, arr_t))
    return legs


def load_credit(path: Path, bases: list[str]) -> CreditConstraint:
    """credit_constrains.csv — spec §3.3.2.

    Two shipped layouts (A-D4): instances 1-3 have a slack header + ONE distribution
    row; instances 4-7 have the full multi-scenario table whose first data row is
    labeled 'initial'. The active cap is the first row in both cases.
    """
    rows = _rows(path, skip_comment=False)
    m = re.search(r"slack added\s*:\s*([\d.]+)%", rows[0][1][0])
    slack = float(m.group(1)) if m else None
    header = rows[1][1]
    if header[0].lower() != "base":
        raise SchemaError(f"{path}: bad column header {header!r}")
    cols = header[1:]
    if set(cols) != set(bases):
        raise SchemaError(f"{path}: bases {cols} != listOfBases bases {bases}")
    scenarios: dict[str, dict[str, float]] = {}
    for lineno, cells in rows[2:]:
        if len(cells) != len(cols) + 1:
            raise SchemaError(f"{path}:{lineno}: expected {len(cols)+1} fields")
        label = cells[0].strip('"')
        try:
            scenarios[label] = {b: float(v) for b, v in zip(cols, cells[1:])}
        except ValueError as e:
            raise SchemaError(f"{path}:{lineno}: non-numeric credit value ({e})") from e
    if not scenarios:
        raise SchemaError(f"{path}: no credit distribution rows")
    active = next(iter(scenarios))
    return CreditConstraint(slack, active, scenarios[active],
                            scenarios if len(scenarios) > 1 else None)


def load_availability(path: Path, bases: list[str], n_days: int = 31) -> CrewAvailability:
    """crew_avail_const.csv — spec §3.4.3."""
    rows = _rows(path, skip_comment=False)
    m = re.search(r"([\d.]+)%\s*slack added", rows[0][1][0])
    slack = float(m.group(1)) if m else 0.0
    header = rows[1][1]
    if header[0].lower() != "base":
        raise SchemaError(f"{path}: bad column header {header!r}")
    cols = tuple(header[1:])
    if set(cols) != set(bases):
        raise SchemaError(f"{path}: bases {cols} != listOfBases bases {bases}")
    table: dict[int, dict[str, int]] = {}
    for lineno, cells in rows[2:]:
        dm = re.match(r"^Day(\d+)$", cells[0])
        if not dm:
            raise SchemaError(f"{path}:{lineno}: bad day label {cells[0]!r}")
        day = int(dm.group(1))
        if len(cells) != len(cols) + 1:
            raise SchemaError(f"{path}:{lineno}: expected {len(cols)+1} fields")
        table[day] = {b: int(v) for b, v in zip(cols, cells[1:])}
    if sorted(table) != list(range(1, n_days + 1)):
        raise SchemaError(f"{path}: days present {sorted(table)} != 1..{n_days}")
    return CrewAvailability(slack, cols, table)


def strip_leg_ref(token: str) -> tuple[str, bool]:
    """Return (bare_leg_id, is_deadhead) from a solution-file token (A-D5)."""
    token = token.strip().rstrip("; ").rstrip()
    is_dh = token.startswith("TDH_")
    core = re.sub(r"^(PAL_|TDH_AGR_|TDH_LEG_|TDH_|AGR_)+", "", token)
    if not core.startswith("LEG_"):
        core = "LEG_" + core  # TDH_AGR_03_19 -> refers to LEG_03_19 (deadhead on that leg)
    if not LEG_ID_RE.match(core):
        raise SchemaError(f"unparseable leg reference {token!r}")
    return core, is_dh


def load_initial_solution(path: Path, known_legs: set[str] | None = None,
                          on_unknown: str = "error") -> list[Pairing]:
    """initialSolution.in — spec §4.3: 'Pairing N : Base B : LEG..., LEG...;' lines.

    on_unknown: 'error' raises on a leg id absent from known_legs; 'drop' silently
    removes it from the pairing (rare carry-in/out artifacts, A-D9: one occurrence
    across all 7 shipped instances).
    """
    if not path.exists():
        raise SchemaError(f"{path}: file not found")
    pairings: list[Pairing] = []
    pat = re.compile(r"^Pairing\s+(\d+)\s*:\s*Base\s+(\S+)\s*:\s*(.+);$")
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line in ("Solution = {", "};"):
            continue
        m = pat.match(line)
        if not m:
            raise SchemaError(f"{path}:{lineno}: unparseable pairing line: {line[:80]!r}")
        pid, base, legs_str = int(m.group(1)), m.group(2), m.group(3)
        ids, dhs = [], []
        for tok in legs_str.split(","):
            leg_id, is_dh = strip_leg_ref(tok)
            if known_legs is not None and leg_id not in known_legs:
                if on_unknown == "drop":
                    continue
                raise SchemaError(f"{path}:{lineno}: unknown leg {leg_id} in pairing {pid}")
            ids.append(leg_id)
            dhs.append(is_dh)
        if ids:
            pairings.append(Pairing(pid, base, tuple(ids), tuple(dhs)))
    if not pairings:
        raise SchemaError(f"{path}: no pairings parsed")
    return pairings


def load_solution0_bases(path: Path) -> dict[str, str]:
    """solution_0 — spec §4.5. We extract employee -> base (for preferences/vacations)."""
    if not path.exists():
        raise SchemaError(f"{path}: file not found")
    out: dict[str, str] = {}
    pat = re.compile(r"^schedule\s+\d+\s+(\S+)\s+\((\S+)\)\s*:")
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(raw.strip())
        if m:
            out[m.group(1)] = m.group(2)
    if not out:
        raise SchemaError(f"{path}: no schedules parsed")
    return out


def load_vacations(path: Path) -> list[Vacation]:
    """personalizedEmployees.csv — spec §3.1.2."""
    rows = _rows(path)
    header = [h.lower() for h in rows[0][1]]
    expected = ["employee", "base", "vacationname", "startdate", "starthour",
                "enddate", "endhour"]
    if header != expected:
        raise SchemaError(f"{path}:1: bad header {header!r}")
    out = []
    for lineno, cells in rows[1:]:
        if len(cells) != 7:
            raise SchemaError(f"{path}:{lineno}: expected 7 fields")
        emp, base, name, sd, sh, ed, eh = cells
        out.append(Vacation(emp, base, name,
                            to_horizon_minutes(sd, sh), to_horizon_minutes(ed, eh)))
    return out


def load_preferences(path: Path, known_legs: set[str] | None = None) -> list[LegPreference]:
    """PreferredAirLegs.csv — spec §3.2.2 (variable-length rows)."""
    rows = _rows(path)
    header = [h.lower() for h in rows[0][1][:2]]
    if header[0] != "employee":
        raise SchemaError(f"{path}:1: bad header {rows[0][1]!r}")
    out = []
    for lineno, cells in rows[1:]:
        emp, legs = cells[0], [c for c in cells[1:] if c]
        for leg in legs:
            if not LEG_ID_RE.match(leg):
                raise SchemaError(f"{path}:{lineno}: bad leg id {leg!r}")
            if known_legs is not None and leg not in known_legs:
                raise SchemaError(f"{path}:{lineno}: unknown leg {leg}")
        out.append(LegPreference(emp, tuple(legs)))
    return out


def _day_file(root: Path, day: int) -> Path:
    """Spec says day_XX.csv (2-digit); shipped data uses day_X.csv (A-D1). Accept both."""
    for name in (f"day_{day}.csv", f"day_{day:02d}.csv"):
        p = root / name
        if p.exists():
            return p
    raise SchemaError(f"{root}: missing day file for day {day}")


def load_instance(root: str | Path, *, n_days: int = 31, name: str | None = None) -> Instance:
    """Load a full instance directory, validating every file present."""
    root = Path(root)
    airports = load_bases(root / "listOfBases.csv")
    bases = [a.code for a in airports.values() if a.is_base]

    legs: dict[str, Leg] = {}
    for day in range(1, n_days + 1):
        for leg in load_day(_day_file(root, day), day, airports):
            if leg.leg_id in legs:
                raise SchemaError(f"duplicate leg id {leg.leg_id}")
            legs[leg.leg_id] = leg

    # spec/instance1 spell it 'constrains', instances 2-7 'constraints' (A-D11)
    credit = None
    for fname in ("credit_constrains.csv", "credit_constraints.csv"):
        if (root / fname).exists():
            credit = load_credit(root / fname, bases)
            break
    avail = load_availability(root / "crew_avail_const.csv", bases, n_days) \
        if (root / "crew_avail_const.csv").exists() else None

    init = load_initial_solution(root / "initialSolution.in", set(legs), on_unknown="drop") \
        if (root / "initialSolution.in").exists() else []
    emp_base = load_solution0_bases(root / "solution_0") \
        if (root / "solution_0").exists() else {}
    vacations = load_vacations(root / "personalizedEmployees.csv") \
        if (root / "personalizedEmployees.csv").exists() else []
    prefs = load_preferences(root / "PreferredAirLegs.csv", set(legs)) \
        if (root / "PreferredAirLegs.csv").exists() else []

    return Instance(name or root.name, airports, legs, credit, avail,
                    init, vacations, prefs, emp_base)
