# MDP Design — Sequential Pairing Construction

## Granularity decision

Candidates considered:

1. **Flight-by-flight resource assignment (the paper's MDP).** Visit flights in
   departure-time order; the action picks which crew (from open/available lists) serves the
   flight. Natural for the paper's multi-agent tabular setting, but the action set is a set of
   *crew identities* — anonymous and permutation-symmetric — which a value network must
   disambiguate through their accumulator states. Credit assignment is diffuse (a pairing is
   only complete much later), and one episode interleaves hundreds of concurrent pairings.
2. **Sequential pairing construction (chosen).** Build one pairing at a time: each step
   appends the next feasible leg to the open pairing or closes it at its base; when no pairing
   is open, the action starts a new pairing at a base. The action set is a set of *legs* —
   objects with rich, learnable features — and every legality rule from the paper factors into
   a per-step mask over that set (Appendix C constraints are all accumulator-monotone, so
   feasibility is decidable at append time). This matches a pointer/set-scoring transformer
   DQN exactly, mirrors how column-generation pricing builds pairings, and keeps episodes to
   |legs| + |pairings| steps.
3. **Pairing-level column selection.** Actions = whole pairings from a generated pool.
   Rejected: needs an external pairing generator (the thing we want to learn), and the action
   space explodes.

Option 2 is equivalent in expressiveness to option 1 — both enumerate covers of the same
connection network (paper §3.2) — but concentrates credit assignment and fits DQN + masking.

## Episode

One episode = one instance (31-day network + constraints + preferences) for one crew class.
Loop: `START(leg)` → `APPEND(leg)*` → `CLOSE` → … until all legs covered or no feasible
action. Terminal reports coverage %.

## State → token sequence (consumed by the ViT-style Q-network)

Observation = `{action_tokens: [K, F] float32, action_mask: [K] bool, global: [G] float32}`,
`K = max_actions` (config; default 64). Token 0 is the CLOSE action; tokens 1… are candidate
legs sorted by departure time (earliest first). If more feasible candidates exist than K−1,
the earliest-departing K−1 are kept (**action-space truncation**; bounded impact because sit
and layover windows already bound the successor set; binds mainly on START steps, where the
earliest-departure ordering mirrors the paper's departure-time traversal — documented
deviation, MEDIUM).

Per-token features F (details in `env/crew_pairing_env.py::TOKEN_FEATURES`):
- action type one-hot (close / start / sit / short / layover)
- dep & arr airport indices (embedded by the network), is-base flags
- time features: day-of-month, time-of-day sin/cos for dep and arr, duration
- buffer to previous leg (normalized), short/critical/NCC indicators, delay risk (flag-gated)
- post-append accumulator ratios: duty flying /max, duty legs /max, duty span /max,
  duties /max, TAFB /max
- base-capacity context: remaining credit ratio at the pairing base, remaining availability
  on the duty start day
- preference score of the leg for the pairing base, vacation-pressure at base
- can-return-to-base flag (see below)

Global features G: fraction of legs covered, fraction of horizon elapsed at the frontier,
open-pairing summary (length, duties, TAFB ratio), per-base remaining credit/availability
aggregates, crew-class id.

## Action semantics & masking (all §5 rules live in the mask)

- **START(leg)** valid iff: leg uncovered; departs a base `b`; effective availability
  `avail(b, day(dep)) > 0` (availability minus vacation pressure, A-F5); credit headroom
  `used(b) + t_leg ≤ cap(b)`.
- **APPEND(leg)** valid iff leg uncovered, `dep_airport = current airport`, and the buffer
  classifies as SIT / SHORT / LAYOVER per the paper's windows (dead zones infeasible):
  - SHORT: `min_turn ≤ buf < min_sit` (same-aircraft proxy, rewarded)
  - SIT: `min_sit ≤ buf ≤ max_sit` (same duty)
  - LAYOVER: `min_layover ≤ buf ≤ max_layover` (duty break; min rest enforced by `min_layover`)
  and all post-append accumulators stay within limits (A24–A41): duty flying time, legs per
  duty, duty span, duties per pairing, TAFB; for LAYOVER additionally availability on the new
  duty's start day and per-base credit for the leg.
  **Duty span** is measured as `arr(j) − duty_first_dep` (equals the paper's
  `λ_j = λ_i + s_ij + t_j` telescoped, with the actual buffer counted for short connections).
- **CLOSE** valid iff a pairing is open, current airport = pairing base, and
  `TAFB ≥ min_tafb`.

### Deadhead actions (added; A-M3)

- **DEADHEAD(leg)** valid iff a pairing is open, the leg departs the current airport within
  the normal buffer windows, the pairing's deadhead budget (`max_per_pairing`) is not
  exhausted, and ½-credit fits the base cap. The leg's coverage status is irrelevant — the
  crew rides as passenger; the leg stays in the uncovered pool if nobody operates it.
  Deadheads add no duty flying time, occupy a μ^c slot (config), and `dh_reserved` candidate
  slots are held for them so operate candidates cannot crowd them out of the token window.
  CLOSE additionally requires ≥ 1 operated leg. Token feature `act_deadhead` marks them.

### Stranding guard

Without deadheads, an open pairing could reach an airport with no feasible continuation and
no way home. Two mitigations (with deadheads enabled, the guard relaxes to static all-legs
reachability, since riding home over any leg chain is always permitted):
1. **Return-reachability mask**: precompute per base `can_return[leg]` by backward DP over the
   static connection DAG (feasible-buffer arcs only); APPEND(leg) is masked unless
   `arr(leg) = base` or `can_return[leg]`. Sound but not complete (ignores duty limits).
2. **Strand fallback**: if an open pairing still has no feasible action, it is **discarded**:
   its legs become permanently uncovered ("dead"), its credit/availability are refunded, a
   large penalty `M` fires (paper Eq. (7) violation branch), and the episode continues with a
   fresh pairing. The feasibility invariant (tests) applies to all *completed* pairings.

## Transition bookkeeping

APPEND updates: covered set, pairing legs, duty accumulators (reset on LAYOVER, duties+1,
availability consumed on the new duty's start day), credit used at base, current
airport/time. CLOSE finalizes the pairing into the solution. START opens a pairing, consumes
availability on day(dep) and credit for the first leg.

## Crew classes

Cockpit and cabin are two env instantiations over the same instance with class-specific
constraint blocks from `config/constraints.yaml`; policies are trained separately with the
same architecture (locked design).

## Reward

See `config/reward.yaml` and docs/paper_notes.md §(c): coverage (per-leg + terminal uncovered
penalty), credit cost, robustness (short-connection reward ρ; static critical-connection
penalty; NCC penalty `(DAT − I − ID)²` when `use_delay_prediction=ON`), preferences, strand
penalty M. γ = 1 within an episode (paper §4.2.3).
