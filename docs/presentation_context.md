# Presentation Context — Deep RL for Airline Crew Pairing

> **Purpose of this file.** Everything a slide-generating AI (or a human) needs to
> build a talk about this project: the problem, the method, the system, the
> results, and the talking points — with concrete numbers. Hand this file plus the
> companion prompt (`docs/presentation_prompt.md`) to a slide generator.
> All numbers below are measured from this repo unless tagged *(target)* or
> *(in progress)*.

---

## 0. One-line summary

We trained a Vision-Transformer-style Deep Q-Network to **construct airline crew
pairings** — legal multi-day tours of duty for cockpit and cabin crews — over a
31-day network, learning **one policy that generalizes across perturbed instances**
and produces solutions that are **feasible by construction** and **more robust**
(fewer tight connections) than a classical cost optimizer.

---

## 1. The problem (business + OR framing)

**Crew pairing** is the core cost driver in airline crew scheduling. A *pairing*
is a sequence of flight legs that starts and ends at the same crew base, obeying a
thick rulebook (duty-hour limits, rest/layover rules, legs-per-duty, total time
away from base, per-base credit-hour caps, crew availability). The goal: cover
every scheduled flight with a set of legal pairings at minimum cost — and, in
practice, with **schedule robustness** so a single delay doesn't cascade.

- Airline crew costs are second only to fuel; small percentage improvements are
  worth millions.
- Classical approach = **column generation / set partitioning** (generate billions
  of candidate pairings, solve a huge integer program). Powerful but expensive to
  build, instance-specific, and optimizes cost with robustness bolted on.
- **Our angle:** learn a *policy* that builds pairings leg-by-leg and **generalizes
  to new, perturbed schedules without re-solving from scratch** — with all
  feasibility guaranteed and robustness baked into the reward.

**Data.** Real GERAD/Quesnel benchmark instances (`instance1`–`instance7`): a
31-day flight network, crew availability by base and day, per-base credit-hour
caps, crew preferences, and a reference `initialSolution.in` used as a baseline.

---

## 2. What's novel / the research contribution

Adapted from **Ding et al., *Aerospace* 2025, 12(5), 444** (RL for crew
scheduling), with these deliberate design choices (all documented with
HIGH/MEDIUM/LOW confidence tags in `docs/assumptions.md`):

1. **Sequential pairing construction MDP** (build one pairing at a time) rather
   than the paper's flight-by-flight crew-assignment MDP — concentrates credit
   assignment and maps cleanly onto a set-scoring transformer. (See
   `docs/mdp_design.md` for the three granularities considered and why this wins.)
2. **All feasibility rules live in the action mask** → the agent *cannot* emit an
   illegal move. Zero feasibility violations by construction (verified by an
   independent re-checker over random rollouts).
3. **One policy generalizes across instances.** We train on 40 perturbed variants
   of an instance (time jitter, leg subsampling, capacity resampling) and evaluate
   on a **disjoint held-out split** — testing generalization, not memorization.
4. **Multi-objective reward**: coverage + credit cost + robustness (rewarding
   robust "short" connections, penalizing fragile "critical" connections) +
   crew preferences.
5. **Deadheads as first-class MDP actions** (in progress) — crew riding as
   passengers to reposition, with ½ credit, budget caps, and reachability guards.
6. **Live dashboard** — watch the agent construct a solution leg-by-leg, click any
   connection to see flight + crew detail, and generate-and-solve a fresh instance
   from the browser.

---

## 3. The MDP (how the agent thinks)

**Episode** = one full instance for one crew class. The agent repeatedly:
`START(leg)` → `APPEND(leg)` … → `CLOSE`, opening pairings at bases and closing
them back at base, until all legs are covered or no legal action remains.

**Actions**
- `START(leg)` — open a new pairing at a base.
- `APPEND(leg)` — extend the open pairing with the next leg (connection type is
  automatically **SIT** / **SHORT** / **LAYOVER** by ground-time window).
- `DEADHEAD(leg)` — ride as passenger to reposition (½ credit, budget-capped). *(in progress)*
- `CLOSE` — finish the pairing back at its base.

**Feasibility = the mask.** Every rule (duty flying-hour limit, legs-per-duty,
duty span, duties-per-pairing, time-away-from-base, per-base credit caps, crew
availability, connection-window legality, return-to-base reachability) is checked
*before* an action is offered. The network only ever chooses among legal moves.

**State → tokens.** The observation is a set of candidate-action tokens (one per
legal leg + a CLOSE token), each a ~30-dim feature vector: action type, departure/
arrival airport IDs, time-of-day (sin/cos) and day-of-month, block time, buffer to
previous leg, short/critical/robustness indicators, post-append accumulator ratios
(how full the duty/pairing is), per-base remaining credit and availability,
preference score, and a "can I still get home?" flag. Plus a global context vector
(fraction of legs covered, horizon elapsed, open-pairing summary, per-base
aggregates, crew-class id).

**Reward (multi-objective, γ = 1 within an episode)**
- **Coverage**: per-leg reward for covering a flight + terminal penalty for
  uncovered legs.
- **Cost**: credit-hour cost.
- **Robustness**: reward for **short connections** (same-aircraft, resilient);
  squared penalty for **critical connections** (buffer below a safety threshold —
  a delay here cascades).
- **Preferences**: crew base-preference score.
- **Strand penalty** `M`: large penalty if a pairing gets stuck with no legal
  continuation and no way home (its legs are refunded and left uncovered).

**Measured episode scale** (talking point — "how big is one episode?"):
- **~931–938 environment steps per episode** on `instance1`.
- Legal actions scored per step: **~56 on START steps**, **~3.8 on APPEND steps**
  (median 2), **~11 on average** — the mask keeps the branching factor tiny.
- **DQN generates exactly one successor state per step** (standard TD learning):
  the label is `r + γ·max_a Q(s′, a)`, not an enumeration of child states. Search
  modes (below) are the only place we expand multiple children per node.

---

## 4. The model (ViT-style Double/Dueling DQN)

- **Airport-ID embeddings** + a numeric-feature projection → per-token embeddings.
- A learned **context token** (like ViT's [CLS]) + **TransformerEncoder** (self-
  attention over the candidate set) → each candidate attends to every other.
- **Dueling per-token Q-head**: value + advantage → Q per action.
- **Masked ε-greedy** action selection (illegal actions get −∞).
- Training tricks: **Double DQN** (decoupled action selection/eval),
  **Prioritized Experience Replay** (float16 tokens to save memory), **Huber
  loss**, gradient clipping, mixed precision.
- Config: `d_model 192`, depth 4, `d_ff 384` (`config/model.yaml`).

**Why a transformer?** The candidate set has no fixed order and variable size;
self-attention scores each leg *in the context of the others available*, which is
exactly what a pairing builder needs ("is this the best next leg given my other
options and my current duty state?").

---

## 5. Inference-time search (better solutions from the same policy)

Greedy decoding takes argmax-Q each step. We added two search modes that reuse the
value network as a heuristic (`search.py`):

- **Beam search** — keep the *W* best partial constructions, expand the top-*M*
  Q-ranked actions of each, score by `realized reward + max-Q of successor`. All
  frontier evaluations batched per depth.
- **A\*-style anytime best-first** — a priority queue on `f = g + h`
  (`g` = realized reward, `h` = max-Q). Seeded with a full **greedy dive** so the
  result is **provably never worse than greedy** — the search budget is pure
  upside.

**Honesty note (good slide):** the learned heuristic is *not admissible*, so this
is "anytime best-first with a learned heuristic," not textbook-optimal A\*. The
only admissible bound ("all remaining legs covered, no penalties") is so loose that
true A\* degenerates to breadth-first search over an astronomically large state
graph. We say so explicitly in the code.

**Measured lift:** beam 8×4 vs greedy on held-out seeds: 0.612→0.651, 0.613→0.647,
tie at 0.687 — roughly **+4 coverage points** for ~3× the wall-clock (~9 s vs ~3 s
per instance).

---

## 6. The system / engineering (what was actually built)

Full runnable pipeline (see `docs/CODEBASE.md` for the file-by-file guide):

`data loader → instance generators → perturbation → masked environment → reward →
ViT-DQN → training loop → evaluation → live dashboard → paper exports`

- **Decoupled live dashboard.** Trainer appends JSONL events to
  `runs/<run>/events.jsonl`; a FastAPI server tails by byte offset; a vanilla-JS
  client polls. Training never blocks on rendering.
- **Dashboard features:** graph view of the constructed solution, a replay
  scrubber, **click any connection line** to see the flight (route, times, block
  time), **which pairing operates it**, how it joined (sit/short/layover), any
  deadhead riders, and the step's reward breakdown. A **"✈ New instance + solve"**
  button generates a fresh unseen instance and solves it live with A\*/beam/greedy.
- **Reproducibility:** we pin SDPA backends and enable deterministic algorithms
  (`pin_inference_determinism()`) after discovering CUDA cross-process
  non-determinism (attention-backend selection varied per process launch and made
  identical rollouts differ). Documented as assumption A-M4.
- **Testing:** **84 tests** — loader schema, generator ports, masking rules,
  feasibility invariant (independent re-checker, both crew classes, delay ON/OFF),
  reward paths, model/replay smoke, dashboard API.
- **Machine:** Windows 11, RTX 5070 Ti Laptop 12 GB. GPU ≈ **8.3 s/episode**
  (d192/depth-4); CPU fallback ≈ 25 s/episode.

---

## 7. Results (the money slides)

### Headline
One ViT-DQN policy per crew class, trained across 40 perturbed instance variants,
generalizes to a **held-out** split:

| Policy | Held-out mean coverage | vs baselines |
|---|---|---|
| **Cockpit** (`multi-cockpit`) | **0.629** | vs 0.47 random, 0.528 single-instance |
| **Cabin** (`multi-cabin`) | **0.658** | cabin's looser duty limits admit more continuations |

- **Zero feasibility violations** by construction (independent re-checker).
- **Generalization gap** (train vs held-out coverage) at plateau ≈ **0.00–0.05** —
  the policy is not memorizing.
- Multi-instance training closes **~10 coverage points** vs a single-instance
  policy (0.528 → 0.63) on the same held-out split.

### Robustness (the qualitative win)
Against the GERAD reference solution (a pure cost optimizer), by the **paper's own
metrics**:

| Metric (mean over held-out) | Our policy | GERAD baseline |
|---|---|---|
| Short (robust) connections | **~53** | 10 |
| Critical (fragile) connections | **85** | 310 |

The baseline covers ~1.6× as many legs (it uses deadheads; coverage 1.0) but even
**per covered leg its critical-connection rate is ~2.3× ours** — our solutions are
markedly more delay-resilient. The trade is raw coverage (0.63 vs 1.0-with-
deadheads) — which the deadhead extension targets.

### Why coverage isn't 100% (honest diagnosis — good slide)
Terminal-state autopsy of uncovered legs:
- **~52%** depart *non-base* airports and got orphaned — reachable only by
  **deadheading** (originally unmodeled). → motivates the deadhead extension.
- **~20%** depart a base whose **availability is exhausted** (40/93 base-day cells
  hit zero).
- **~25%** blocked by the **stranding guard** (thin remaining network).
- **Credit caps never bind.**

Coverage levers, ranked by this evidence: **(1) deadhead actions**, (2) crew
availability slack, (3) inference-time search, (4) longer exploration schedule.

### Deadhead extension *(in progress — retraining at ~ep 377/700)*
Deadheads implemented as first-class actions (½ credit, ≤4/pairing, ≥1 operated leg
to close, hop-bounded reachability guard tuned to `max_reach_hops: 3` by a
deterministic sweep). Mid-training health check (ep 300): cockpit **0.621**
coverage / 17 strands, cabin **0.599** / 15 — on track; final held-out numbers land
when the runs hit ep 700. *(Present as "extension underway," not a final result.)*

---

## 8. Suggested slide outline (~14 slides)

1. **Title** — Deep RL for Airline Crew Pairing (American Airlines theme).
2. **The problem & why it matters** — crew cost, feasibility, robustness.
3. **Classical approach vs our angle** — column generation vs a generalizing policy.
4. **Contribution in one slide** — the 6 design choices (§2).
5. **The MDP** — START/APPEND/CLOSE, the airport-hopping picture.
6. **Feasibility = the mask** — the agent can't cheat; zero violations.
7. **State as a token set + the reward** — multi-objective (coverage/cost/robustness/prefs).
8. **The model** — ViT-style Double/Dueling DQN; why attention over the candidate set.
9. **Training setup** — 40 perturbed instances, disjoint held-out split, generalization test.
10. **Results: coverage** — 0.629 / 0.658, gap ≈ 0, vs random/single-instance.
11. **Results: robustness** — 53 vs 10 short, 85 vs 310 critical (the real win).
12. **Inference-time search** — beam/A\*, +4 pts, the honest admissibility note.
13. **The live system** — dashboard screenshot, click-a-connection, solve-a-new-instance.
14. **Diagnosis + roadmap** — why not 100%, the deadhead extension, next levers.
15. *(optional)* **Backup:** MDP scale (~935 steps/episode, 1 successor/step), test suite, reproducibility (A-M4).

---

## 9. Key numbers cheat-sheet (for captions / speaker notes)

- Horizon: **31 days**; instances: GERAD/Quesnel `instance1–7`.
- Held-out coverage: **cockpit 0.629 / cabin 0.658**; random **0.47**;
  single-instance **0.528**.
- Generalization gap ≈ **0.00–0.05**.
- Robustness: **~53 vs 10** short connections; **85 vs 310** critical.
- Beam search: **+~4 coverage points** (0.61→0.65) at ~3× wall-clock.
- Episode: **~935 env steps**; **~11 legal actions/step** avg (56 START / 3.8 APPEND);
  **1 successor/step** in DQN (labels = `r + γ·max Q`).
- Model: **d_model 192, depth 4**, Double + Dueling DQN, PER, Huber.
- Training: **~8.3 s/episode** on GPU; **84 tests** green; **0** feasibility violations.
- Deadheads *(in progress)*: ½ credit, ≤4/pairing, `max_reach_hops 3`; ep-300 health
  0.621 (cockpit) / 0.599 (cabin).

---

## 10. Framing tips (tone)

- Lead with **robustness**, not raw coverage — it's the honest, defensible win and
  differentiates us from the cost-only baseline.
- Be upfront about the **coverage gap** and *why* (the diagnosis slide builds
  credibility; it shows you understand the failure modes).
- Emphasize **feasible-by-construction** — reviewers of OR work care that the RL
  agent never produces an illegal schedule.
- The **live dashboard** is the memorable demo moment — show it.
- Keep the **A\* admissibility caveat** in — it signals rigor, not weakness.
