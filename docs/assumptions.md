# Modeling Assumptions (living document)

Every assumption carries a confidence tag:
**HIGH** = directly supported by the paper/data spec/data itself.
**MEDIUM** = clear intent, minor reconstruction.
**LOW** = reconstructed/invented; flagged for user review.

## Data

- **A-D1 (HIGH).** Actual day files are named `day_1.csv … day_31.csv` (no zero padding),
  although the GERAD spec (§2.3) says 2-digit format. Leg IDs inside *do* use 2-digit days
  (`LEG_01_0`). Loader accepts both filename forms.
- **A-D2 (HIGH).** `day_x.csv` headers start with `#` (`#leg_nb , airport_dep , …`) and fields
  are whitespace-padded; loader strips both.
- **A-D3 (HIGH).** Flight numbers within a day are not necessarily consecutive (spec §2.3);
  observed (e.g. instance1 day 1 has no `LEG_01_7`).
- **A-D4 (MEDIUM).** `credit_constrains.csv` in the provided instances contains only **one**
  distribution row (e.g. `"16.4%64.3%19.3%"`) instead of the multi-row layout in spec §3.3.2.
  We use that row as the per-base credit cap. The row label is the initial distribution.
- **A-D5 (HIGH).** `initialSolution.in` legs prefixed `TDH_` are deadheads
  (credit = ½ × flight time, spec §1). `solution_0` additionally uses `PAL_` (preferred air
  leg), `TDH_AGR_`, `VACATION`, `AST_VACATION_x`, `POST_PAIRING`, `POST_COURRIEL` markers.
  `PAL_`/`TDH_` prefixes wrap the same underlying leg IDs.
- **A-D6 (MEDIUM).** `PreferredAirLegs.csv` / `personalizedEmployees.csv` are not shipped with
  any instance; we regenerate them with Python ports of `EmployeeLegPreferences.cpp` /
  `preferredVacations.cpp` using the shipped `params.txt` defaults (30% employees with
  vacations, 10% of base airlegs preferred).
- **A-D7 (HIGH).** All dates are January 2000 (spec §2.1); carry-in/carry-out flights were
  removed from the data by GERAD, so legs from late-month days appearing in
  `initialSolution.in` pairings (e.g. LEG_29..31) can still be joined into pairings.
- **A-D8 (MEDIUM).** An arrival on day 32 (2000-02-01) is possible for red-eye legs departing
  Jan 31; horizon end is treated as the last arrival, not midnight Jan 31.
- **A-D9 (HIGH).** `initialSolution.in` may reference legs absent from the day files
  (one occurrence: instance3 `LEG_31_38`, a deleted carry-out artifact). The loader drops
  such refs from the pairing and keeps the rest.
- **A-D10 (HIGH).** `listOfBases.csv` header is `airport, status, nbEmployees` in instances
  1–3 but `airport, isBase, nbEmployees` in instances 4–7; loader accepts both.
- **A-D11 (HIGH).** The credit file is `credit_constrains.csv` (spec spelling) in instance1 but
  `credit_constraints.csv` in instances 2–7. Instances 1–3 contain a slack header + one
  distribution row; instances 4–7 the full multi-scenario table (first row `initial`). The
  active cap is the first data row in both layouts; other scenarios are kept for ablations.

## Crew classes

- **A-C1 (LOW, user-locked design).** The GERAD instances model one anonymous crew group. We
  instantiate **cockpit** and **cabin** as two env instances over the same flight network with
  class-specific constraint parameters (`config/constraints.yaml`: `cockpit:`/`cabin:` blocks).
  Cabin duty limits are set slightly looser (longer max duty, more legs) per common industry
  practice — parameters are placeholders for ablation, not calibrated to any airline.

## Feasibility thresholds (see config/constraints.yaml for values + citations)

- **A-F1 (MEDIUM/LOW).** min turn 30 min, sit ∈ [45, 240] min, layover ∈ [600, 1200] min.
  Turn/max-sit/layover come from the paper's worked examples (Figs. 3–4). The paper's
  example min-sit of 30 would make the short-connection window `[min_turn, min_sit)` empty,
  contradicting the paper's own short-connection concept; the GERAD initial solutions'
  smallest duty buffer is 40 min, so we set min_sit = 45 (LOW), giving a small SHORT band
  consistent with both sources.
- **A-F2 (LOW).** Numeric duty/pairing limits (max duty 14 h, max flying 8 h/duty, max 6 legs
  per duty, ≤ 4 duties/pairing, TAFB ≤ 96 h, η_min = 0) reconstructed "from the literature"
  (paper §5.2 does the same); representative of North-American regional ops. η_min defaults
  to 0 because any positive floor forbids single-duty out-and-back pairings, which the GERAD
  initial solutions contain.
- **A-F3 (HIGH).** Pairing starts and ends at the same base (paper A23 + GERAD §1).
- **A-F4 (HIGH).** Per-base credit caps (`credit_constrains.csv`) and per-base per-day crew
  availability (`crew_avail_const.csv`) are hard constraints; a pairing consumes one unit of
  its base's availability on **each day it has a duty operating** (MEDIUM: the GERAD generator
  counts *duties* per base per day in solution_0, §3.4.2 — we mirror that: availability is
  consumed per duty-day, at the pairing's base).
- **A-F5 (MEDIUM).** Vacations (`personalizedEmployees.csv`) reduce that base's availability on
  vacation days: employees on vacation are unavailable, so effective capacity(base, day) =
  min(crew_avail_const, nbEmployees − n_on_vacation). Since pairings are anonymous (no
  named-employee assignment at pairing stage), vacations act through capacity, not through a
  hard per-employee mask. This is the standard pairing↔rostering split.
- **A-F6 (MEDIUM).** Short connection = buffer ∈ [min_turn, min_sit) at the same airport
  between consecutive legs — treated as a same-aircraft connection (no tail data; proxy locked
  by design brief) and therefore feasible and rewarded.

## Reward

- **A-R1 (HIGH).** Robustness terms reproduce paper Eqs. (1)–(5), (7): NCC penalty
  `(DAT − I − ID)²`, CFA/short-connection reward ρ, static critical connection when delay
  prediction is OFF.
- **A-R2 (LOW).** Static critical-connection threshold defaults to buffer `I^f < 15` min
  (smallest vulnerability bucket edge in paper Tables 5–8).
- **A-R3 (LOW).** Delay-risk proxy when `use_delay_prediction=ON`:
  `DAT_i = base + w_c·congestion(AS_i, hour) + w_h·peak(hour) + w_d·duration_factor`, clipped;
  congestion = normalized arrivals/hour at the airport from the instance's own schedule. This
  replaces the paper's STGCN (their delay data is proprietary).
- **A-R4 (MEDIUM).** Coverage, credit-cost and preference terms are our additions (deviation
  #6); weights in `config/reward.yaml`, each toggleable.
- **A-R5 (MEDIUM).** Preference reward: a pairing satisfies a `PreferredAirLegs` preference if
  it covers a preferred leg of an employee stationed at the pairing's base; reward is
  per-satisfied-leg, scaled by base employee count (pairings are anonymous, see A-F5).

## Deadheads (added at user request, replacing the earlier A-M2 "no deadheads")

- **A-M3 (MEDIUM overall).** `DEADHEAD(leg)` is an append-time action: the crew rides any leg
  departing its current airport within the normal buffer windows, regardless of the leg's
  coverage status. Rule choices, each flag-gated in `config/constraints.yaml`:
  - credit = `credit_factor` (0.5) × flight time, charged to the pairing base — GERAD spec §1
    (**HIGH**);
  - excluded from duty flying time `u^c` (crew is not flying), included in duty span λ and
    TAFB η by timestamps, occupies a `μ^c` leg slot by default (**LOW** — airlines differ);
  - max `max_per_pairing` (4) deadheads per pairing, matching TDH counts observed in
    `initialSolution.in` (**MEDIUM**);
  - a pairing must contain ≥ 1 operated leg and must **start** with an operated leg
    (deadhead starts disallowed to keep termination clean; GERAD solutions do contain
    deadhead starts — documented limitation, **MEDIUM**);
  - no robustness/preference/coverage terms on deadhead connections; cost
    `deadhead_per_hour` in `config/reward.yaml` (**our addition**);
  - jumpseat capacity is unmodeled: any number of pairings may deadhead the same leg (**LOW**);
  - with deadheads enabled the stranding guard uses static all-legs reachability (a crew can
    ride home over any leg chain), bounded to `max_reach_hops` further connections (default 3)
    rather than unlimited depth — unbounded reachability made "can get home" true almost
    everywhere once any leg was deadhead-rideable, letting pairings wander deep into
    duty/TAFB/credit dead ends before failing instead of failing early and cheaply. Swept
    empirically on a trained checkpoint (deterministic CUDA inference — see A-M4); coverage
    peaked at hops=3-4, well below the original unbounded/8 guess. **(MEDIUM — swept value,
    not derived; see docs/results.md "deadhead stranding regression".)**
- **A-M4 (HIGH).** CUDA attention-kernel backend selection is non-deterministic **across
  process launches** (deterministic within one process): identical inputs produced different
  greedy rollouts depending on which SDPA backend PyTorch picked at import time, differing
  Q-value tie-breaks cascading into entirely different trajectories. Any diagnostic comparing
  masking/config changes on a frozen checkpoint must pin
  `torch.backends.cuda.enable_flash_sdp(False)`, `enable_mem_efficient_sdp(False)`,
  `enable_math_sdp(True)`, and `torch.use_deterministic_algorithms(True, warn_only=True)` in
  the same process before comparing, or the results are meaningless noise.

## MDP

- **A-M1 (documented in docs/mdp_design.md).** Sequential pairing construction (build one
  pairing at a time, append feasible legs or close at base), not the paper's
  flight-by-flight resource assignment — justified in mdp_design.md; the two are equivalent
  covers of the same connection network but ours matches a single-crew-agent DQN with masking.
