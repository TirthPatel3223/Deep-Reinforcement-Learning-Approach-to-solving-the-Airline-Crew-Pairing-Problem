# Paper Notes — Ding et al., Aerospace 2025, 12(5), 444

**Source:** Ding, C.; Guo, Y.; Jiang, J.; Wei, W.; Wu, W. *"Aircraft Routing and Crew Pairing
Solutions: Robust Integrated Model Based on Multi-Agent Reinforcement Learning."*
Aerospace 2025, 12, 444. https://doi.org/10.3390/aerospace12050444
Extracted from the local PDF `aerospace-12-00444-v2.pdf` (full text, 32 pages). Equations were
recovered from the PDF text layer; each item below carries a confidence tag
(**HIGH** = verbatim/unambiguous, **MEDIUM** = clear intent but notation partially mangled by
extraction, **LOW** = reconstructed).

Notation used throughout: flight `i` precedes flight `j`; `DT_j` = departure time of `j`,
`AT_i` = arrival time of `i`, `AS_i` = arrival station of `i`, `DS_j` = departure station of `j`,
`t_j` = flying time of `j`. Crew parameters (paper Table 3):

| Symbol | Meaning |
|---|---|
| `s_max, s_min` | Maximum and minimum **sit-time** between two consecutive flights |
| `l_max, l_min` | Maximum and minimum **layover** duration between two consecutive flights |
| `s_ij` | sit-time for crew, defined iff `s_min ≤ DT_j − AT_i ≤ s_max` |
| `l_ij` | layover time for crew, defined iff `l_min ≤ DT_j − AT_i ≤ l_max` |
| `N_f` | Number of available crews qualified to serve family f |
| `t^c_max` | Maximum flying time within a duty |
| `μ^c_max` | Maximum number of take-offs within a duty |
| `λ_max` | Maximum duty duration |
| `υ_max` | Maximum number of duties within a pairing |
| `η_max, η_min` | Minimum/maximum time away from the base of a pairing |
| `τ_k` | Minimum turn time of aircraft of type k (ARP, Table 2) |

---

## (a) Connection-feasibility conditions

**Space–time continuity + buffer (HIGH).** The model is an arc-based connection network: each
node is a flight, each arc `(i,j)` a feasible flight pair (§3.2). For any connection, the NCC
definition (§3.3) makes the two structural conditions explicit:
`(i) AS_i = DS_j` (space continuity) and `(ii) DT_j − AT_i ≥ τ_k` (aircraft) or
`DT_j − AT_i ≥ s_min` (crew) (time continuity with minimum buffer).

**Crew arc classes (HIGH, §3.2):**
- `B^f_1` — **within-duty (sit) connections**: crew serves `i` then `j` with
  `s_min ≤ DT_j − AT_i ≤ s_max` (paper text for B1/B2 is duplicated verbatim — an apparent
  typesetting error; the sit/layover split is unambiguous from Table 3 and the duty-accumulation
  constraints (A25) vs (A35), which use `s_ij` on `B^f_1` and increment duty count on `B^f_2`.
  **MEDIUM** for the exact wording, HIGH for the semantics).
- `B^f_2` — **layover (duty-break) connections**: `l_min ≤ DT_j − AT_i ≤ l_max`. A layover ends
  the current duty; the next flight starts a new duty (A35: `v_j = v_i + 1` on `B^f_2`).
- `B^f_s` — **short connections**: buffer below crew minimum sit-time but at/above the aircraft
  minimum turn time. From §1: *"when a crew works on two successive flights without changing
  aircraft, the buffer time between the two flights can be less than the minimum sit-time but
  must be better than the minimum turn time. These connections are defined as short
  connections."* (HIGH). I.e. `τ_k ≤ DT_j − AT_i < s_min`, feasible **only if** the crew stays
  on the same aircraft (linking constraint (A42): `y_ij ≤ x_ij ∀(i,j) ∈ B^f_s`).
- Buffer `< τ_k` ⇒ infeasible for everyone (HIGH, from NCC condition (ii) and τ_k definition).

**Worked example values in the paper's figures (HIGH that they appear; they are illustrative,
not normative):** Fig. 3: minimum turn time 30 min; Fig. 4: *"the specified crew sit-time is
between 30 and 240 min, and the specified layover time is between 600 and 1200 min."*
The paper never states the production values used in the experiments (§5.2: *"we set the
corresponding parameters based on the literature"*), so our `config/constraints.yaml` adopts the
figure values as defaults — tagged MEDIUM there.

## (b) Critical connection and New Critical Connection (NCC)

**Critical connection (HIGH, §3.3 verbatim):** *"This refers to a feasible aircraft or crew
connection (i, j) for which its buffer time, `I^k_ij` or `I^f_ij`, is short."* With planned
buffer times

- Eq. (1): `I^k_ij = DT_j − AT_i − τ_k` (aircraft)
- Eq. (2): `I^f_ij = DT_j − AT_i − s_min` (crew)

The paper does not give a numeric cutoff for "short" in the static (Ahmed-et-al.-style) sense;
the robustness tables bucket vulnerability `VD_ij` into 15–30 / 31–60 / >60 min. Our static
critical-connection threshold (used when delay prediction is OFF) is therefore a config
parameter, default `I^f_ij < 15 min` — **LOW confidence, reconstructed** from the smallest
reported bucket edge.

**New critical connection (HIGH, §3.3 verbatim):** *"This refers to a feasible aircraft or crew
connection (i, j), where the planned buffer time `I^k_ij` or `I^f_ij` is insufficient for
absorbing the predicted delay time `DAT_i` of flight i."* Formally (crew case):

> an arc `(i,j) ∈ B^f_NC ⟺ (i) AS_i = DS_j ; (ii) DT_j − AT_i ≥ s_min ; (iii) DAT_i − I_ij > ID`

(The paper's condition (iii) for the crew case prints `DAT_i − I^k_ij > ID`, with an aircraft
superscript `k`; we read this as a typo for `I^f_ij` — **MEDIUM**.)

**Threshold ID (HIGH, verbatim):** *"The threshold ID is set as the 95th percentile (P95) of the
distribution of `DAT_i − I_ij` (historical deviations between predicted delays and buffer time)
to ensure robustness while avoiding over-conservatism."*

**Delay prediction `DAT_i` (HIGH at architecture level, Appendix B):** a spatiotemporal graph
convolutional network (STGCN) over the airport network — spectral graph convolution (Chebyshev
approximation) for space, gated 1-D causal convolutions (GLU) for time, plus an external-feature
module (weather: wind speed/visibility/precipitation; military activity), fused by a linear
layer with tanh output. Airport-graph edge weights: Eq. (A4)
`ω_{p1p2} = (f_{p1p2} − f_min)/(f_max − f_min)` if above sparsity threshold ϖ, else 0, where
`f_{p1p2}` is weekly flight frequency. Trained on VariFlight data (unavailable to us). **Our
deviation:** flag-gated parametric proxy instead (see `env/delay_risk.py` and assumptions.md).

## (c) Reward / penalty terms and weights

**NCC penalties (HIGH, Eqs. (3)–(4)):**

```
p^k_ij = (DAT_i − I^k_ij − ID)^2   if (i,j) ∈ A^k_NC, else 0     (3)
p^f_ij = (DAT_i − I^f_ij − ID)^2   if (i,j) ∈ B^f_NC, else 0     (4)
```

**Crew-follows-aircraft reward (HIGH, Eq. (5) + surrounding text):** if an NCC is chosen but the
crew does **not** change aircraft on it, a compensatory reward `ρ_ij = p^f_ij` cancels the
penalty; for non-NCC connections where crew and aircraft stay together, a fixed reward
`ρ_ij = ρ`, where *"ρ is a fixed value related to the average flight delay"* (numeric value not
given — **LOW**, we default ρ = mean predicted delay in minutes, configurable).

```
ρ_ij = p^f_ij  if (i,j) ∈ A^k_NC ∪ B^f_NC
     = ρ       otherwise                                          (5)
```

**MIP objective (HIGH, Eq. (6)):**
`max Σ_{(i,j)∈A^k∪B^f} ρ_ij z_ij − Σ_{(i,j)∈A^k_NC} p^k_ij x_ij − Σ_{(i,j)∈B^f_NC} p^f_ij y_ij`
where `z_ij = 1` iff crew serves the same aircraft on consecutive flights i, j
(z = x·y via (A43)–(A45)).

**Step reward in the MDP (HIGH, Eq. (7)):** with `(i_a, j_a)` the newly generated connection
after action `a_{s_t}`:

```
r_t =  ρ_(ia,ja)      if x_(ia,ja) = 1 and y_(ia,ja) = 1        (crew follows aircraft)
      −p^k_(ia,ja)    if (ia,ja) ∈ A^k_NCC
      −p^f_(ia,ja)    if (ia,ja) ∈ B^f_NCC
       M              if I_violate(a_t) = 1                      (large penalty value)
       0              otherwise                                   (7)
```

`I_violate = 1` iff aircraft maintenance or crew rules are violated after the action. `M` is "a
large penalty value" — numeric value not given (**LOW**; ours in `config/reward.yaml`).
Additionally (§4.2.3, HIGH): infeasible short connections discovered at episode end receive a
negative reward *"related to the number of iteration rounds"* — repeated infeasible short
connections are punished increasingly (exact schedule not given, **LOW**).

**Discount (HIGH):** γ = 1 (*"to maximize the total cumulative rewards"*).

**No other cost terms:** the paper's objective contains **no crew-cost/credit term, no coverage
term, and no preference term** — coverage is enforced by assignment constraints (A20)–(A21) and
cost is out of scope there. Our coverage/credit/preference reward components are **our
additions** driven by the GERAD data contract; flagged as deviations in assumptions.md.

## (d) Duty / pairing legality rules (Appendix C.2, all HIGH unless noted)

Crew accumulators, updated along arcs (quadratic constraints; `B^f_D` = dummy start arcs from
base, `B^f_A` = dummy arrival arcs to base):

1. **Coverage/partitioning** (A20)–(A21): each flight has exactly one predecessor and one
   successor in the crew network (every leg covered exactly once).
2. **Crew capacity** (A22): number of pairings started ≤ `N_f`.
3. **Flow conservation per base** (A23): pairings starting at base p = pairings ending at p —
   i.e. **a pairing starts and ends at the same base**.
4. **Duty flying time** (A24)–(A26): `u^c_j` resets to `t_j` on layover/start arcs
   (`B^f_2 ∪ B^f_D`), accumulates `u^c_j = u^c_i + t_j` within a duty (`B^f_1`);
   `u^c_j ≤ t^c_max`.
5. **Take-offs per duty** (A27)–(A29): `μ^c_j` resets to 1 on layover/start, increments within
   duty; `μ^c_j ≤ μ^c_max`. (This bounds **legs per duty**.)
6. **Duty duration** (A30)–(A32): `λ_j` resets to `t_j` on layover/start; within a duty
   `λ_j = λ_i + s_ij + t_j`; `λ_j ≤ λ_max`.
7. **Duties per pairing** (A33)–(A36): `v_j` = 1 on start arcs, unchanged within duty,
   `v_j = v_i + 1` across layovers; `v_j ≤ υ_max`.
8. **Time away from base (TAFB)** (A37)–(A41): `η_j = t_j` on start arcs;
   `η_j = η_i + s_ij + t_j` within duty; `η_j = η_i + l_ij + t_j` across layovers;
   (A40) `η_i ≥ η_min` on arrival arcs (minimum pairing span);
   (A41) prints `t_j ≤ η_j ≤ η_min` — read as typo for `η_j ≤ η_max` given Table 3
   (**MEDIUM**, reconstructed).
9. **Min rest between duties** is implied by `l_min` (layover lower bound) on `B^f_2` arcs
   (HIGH).
10. **Linking / short connections** (A42): `y_ij ≤ x_ij` on `B^f_s` — a crew may take a short
    connection only if the same aircraft flies it.

No numeric values for `t^c_max, μ^c_max, λ_max, υ_max, η_min, η_max, N_f` are given in the
paper (§5.2 defers to "the literature"). Defaults + confidence tags live in
`config/constraints.yaml`.

## (e) MDP: state / action / transition / algorithm (§4.2–4.3)

- **State (HIGH, §4.2.1):** `s_t = (FlightInfo_t, PreviousAssignment)`. FlightInfo has five
  dimensions: departure airport, departure time, arrival airport, arrival time, flying time.
  PreviousAssignment: flight number + assigned aircraft + assigned crew at step t−1. *"each
  element in the set of states can be arranged incrementally according to the departure time of
  each flight"* — i.e. **flights are visited in departure-time order** and the decision is which
  resource (aircraft/crew) serves the current flight.
- **Action (HIGH, §4.2.2):** assign an aircraft or crew to the flight state `s_t`; the action
  space is *"dynamically constrained by a comprehensive set of rules (Constraints (A6)–(A46))"*
  — i.e. hard feasibility masking of the candidate resource lists.
- **Transition (HIGH, §4.3):** bookkeeping over resource lists — used (`IU`), not-in-use
  (`NIU`), in-maintenance/layover (`IM`/`IL`), feasible candidates (`FC`), non-NCC candidates
  (`N-NCC`). Steps 1–6: prefer non-NCC candidates; take NCC ones (with penalty) only when no
  non-NCC candidate exists; open a new resource from `NIU` when `IU` has no feasible candidate.
- **Reward:** Eq. (7) above. **Episode:** traverse all flights (departure-time order), then
  update values.
- **Learning algorithm (HIGH, §4.1, §4.3):** *tabular Monte-Carlo control* with ε-greedy
  exploration; Q-table update Eq. (14): `Q(s,a) ← Q(s,a) + α (G_e − Q(s,a))`; return baseline
  switch Eq. (12)–(13): raw return for episodes `e ≤ E2`, mean-baselined return
  `G_e − G_average` for `E2 < e ≤ E1`; learning rate α = 0.1 if `G_{e+1} ≤ G_e` else 0.2;
  γ = 1. Two cooperative agents (aircraft agent split into sub-agents per subfleet; crew agent
  per family) sharing global information.
- **Scale/runtime (HIGH, §5):** largest instance 1239 flights; RL converges within 1800
  episodes, ≈2.4 h on CPU; state-space sizes 1.2e4–6.8e7.

## Delay-propagation simulation (used for evaluation, HIGH, Eq. (16))

`PD_j = max(DT_i + t_i + τ_k + PD_i + RD_i − DT_j, 0)` with `RD_i` the realized (actual) delay
of flight i — useful for our evaluation module.

---

## Intentional deviations in this project (locked by the user's design brief)

| # | Paper | Ours |
|---|---|---|
| 1 | Two agents (aircraft + crew), integrated ARP+CPP | **Crew agent only**; "crew follows aircraft" approximated by a **short-connection proxy** (day_x.csv has no tail numbers): consecutive legs at the same airport with buffer in `[min_turn, min_sit)` are treated as same-aircraft short connections and rewarded |
| 2 | Daily/operational horizon (3-day schedules) | **31-day monthly horizon** (GERAD instances) |
| 3 | Tabular Q (Monte Carlo control) | **Transformer (ViT-style) Double/Dueling DQN with prioritized replay** |
| 4 | Retrain per instance | **One policy generalizing across many (perturbed) instances**, held-out eval |
| 5 | STGCN delay prediction on VariFlight data | **Flag-gated parametric delay-risk proxy** (`use_delay_prediction`); OFF ⇒ static critical-connection term only |
| 6 | Objective = robustness only (Eq. 6) | **Multi-objective weighted reward**: coverage + cost/credit + robustness + crew preferences (GERAD constraints: per-base credit caps, per-base-per-day crew availability, vacations, preferred legs) |
| 7 | One crew family | **Cockpit and cabin crew classes**, separate policies sharing one architecture |
