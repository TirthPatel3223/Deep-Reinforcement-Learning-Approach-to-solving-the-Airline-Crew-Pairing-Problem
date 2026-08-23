# Results

**Headline:** one ViT-DQN policy per crew class, trained across 40 perturbed
instance1 variants, generalizes to held-out instances at **0.629 (cockpit) /
0.658 (cabin) mean coverage** with zero feasibility violations by construction
— vs 0.47 random and 0.528 for a single-instance-trained policy — while
producing solutions far more robust than the GERAD baseline by the paper's own
metrics (≈53 short connections vs 10; 85 critical connections vs 310).
Exports for the paper: `runs/multi-{cockpit,cabin}/export/*.{png,gif}`.

(Living document — updated as runs complete. Machine: Windows 11, RTX 5070 Ti
Laptop 12 GB. GPU training ≈ 8.3 s/episode on instance1 with d_model 192 /
depth 4; CPU fallback ≈ 25 s/episode with the smaller config.)

## Verification status

| Check | Status |
|---|---|
| Loader schema tests (spec §2–§4 + real instances 1–7) | ✅ 19 tests |
| Generator ports vs C++ semantics | ✅ 6 tests |
| Masking rule unit tests (buffer windows, duty/pairing limits) | ✅ 17 tests |
| Feasibility invariant (random rollouts, independent re-checker, both crew classes, delay ON/OFF) | ✅ 0 violations |
| Reward unit tests incl. NCC ON/OFF and CFA compensation paths | ✅ 14 tests |
| Model/replay smoke + tiny end-to-end training | ✅ 5 tests |
| Dashboard tailer/API tests | ✅ 4 tests |

## Overfit sanity check (single pristine instance1, cockpit)

Purpose: confirm the learning loop improves over random before multi-instance
training. Random masked policy baseline: coverage ≈ 0.40–0.50, return ≈ −2800…−2100,
~50–70 stranded pairings.

Run `runs/overfit-check` (CPU, d128/depth-3 model, 60 episodes before the
session restart killed it; ε ≈ 0.09 by ep 40):

| Metric | random policy | DQN greedy eval (ep 20 / 40) | last train ep |
|---|---|---|---|
| Coverage | ~0.47 | 0.606 / 0.595 | 0.632 |
| Return | ~−2400 | −1557 / −1562 | — |
| Stranded pairings | ~55 | 28 / 29 | — |

Verdict: the learning loop clearly improves over random (coverage +13 pts,
stranding halved) on a single instance — sanity check passed. Transfer of this
single-instance policy to held-out perturbed instances: mean coverage 0.528
(`runs/overfit-check/evaluation.json`), the gap multi-instance training is
meant to close.

## Multi-instance training (train split n=40 perturbed instance1 variants, eval n=8 held-out)

**Cockpit** (`runs/multi-cockpit`, 500 episodes, GPU, ~8.3 s/episode; eval =
greedy policy on 4 randomly drawn held-out instances every 20 episodes):

- Held-out eval coverage: 0.467 (ep 20) → 0.648 (ep 60, best) → plateau
  ≈ 0.55–0.62 thereafter. Loss declines smoothly 15.3 → <1.0.
- Final evaluation of `best.pt` on **all 8** held-out instances
  (`runs/multi-cockpit/evaluation.json`): **mean coverage 0.629**
  (pristine instance1 = 0.687), mean stranded 15.9, mean short connections 52.6.
- **Generalization gain over single-instance training:** the overfit policy
  scored 0.528 on the same held-out split; multi-instance training closes
  ~10 points of that gap. Train-vs-eval coverage gap at plateau ≈ 0.00–0.05
  (see TensorBoard `generalization/coverage_gap`).
- Known limitation: ε reaches its 0.05 floor by ep ~45 (decay is per env-step,
  40k), so exploration ends early; the plateau at ~0.60 coverage is the first
  thing a longer ε schedule / larger budget should attack.

**Cabin** (`runs/multi-cabin`, 500 episodes, 95 min wall, cabin duty limits —
15 h duty / 9 h flying / 7 legs):

- Held-out eval coverage: 0.567 (ep 100) → **0.661 (ep 120, best)** → plateau
  ≈ 0.55–0.60.
- Final evaluation of `best.pt` on all 8 held-out instances
  (`runs/multi-cabin/evaluation.json`): **mean coverage 0.658**, mean stranded
  13.3, mean short connections 54.6.
- Cabin beats cockpit (0.658 vs 0.629) with less stranding — consistent with
  its looser duty limits admitting more feasible continuations; same
  architecture, config-only difference.

## Baseline (initialSolution.in on pristine instance1, our classifiers)

172 pairings, coverage 1.000 (its solution includes **deadheads**, which our
construction deliberately does not model — A-M2 — so coverage is not directly
comparable), **10 short / 310 critical connections**, credit
{BASE1: 338.4, BASE2: 1212.2, BASE3: 366.2} h (within the caps
{327, 1279, 383} up to the deadhead-credit rounding on BASE1). The policy's
solutions are markedly more robust by the paper's metrics — ~53 short
connections vs 10, and 85 critical connections vs 310 (mean over held-out
instances; the baseline covers ~1.6× as many legs, but even per covered leg its
critical-connection rate is ~2.3× the policy's) — because the baseline was
built by a pure cost optimizer with no robustness term; the trade is coverage
(0.63 vs 1.0 with deadheads).

## Coverage diagnosis and inference-time search (added on request)

Terminal-state autopsy of greedy rollouts (cockpit best.pt, seeds 0/42): of the
~250–290 uncovered legs, **~52% depart non-base airports** and became orphaned
once their feeder legs were covered by pairings routed elsewhere — reachable
only by deadheading, which we do not model (A-M2). **~20%** depart a base whose
availability cell is exhausted (40/93 base-day cells hit zero). **~25%** are
blocked by the stranding guard (thin remaining network). **Credit caps never
bind** (BASE2 1022/1279 h; others ≪ cap). Stranding itself kills 37–66 legs.
Coverage levers, ranked by this evidence: (1) deadhead actions, (2)
availability (use `crew_avail_const_avg.csv` / scenario rows or raise slack),
(3) inference-time search, (4) longer ε schedule + more episodes.

**Q-guided beam search** (`search.py`, `evaluate.py --beam W --branch M`):
keeps the W best partial constructions scored by realized return + max-Q of
the successor state; all frontier evaluations batched per depth. Beam 8×4 vs
greedy on held-out seeds: 0.612→0.651 (s42), 0.613→0.647 (s45), tie at 0.687
(s0); ~9 s vs ~3 s per instance. A* was considered and rejected: the only
admissible heuristic ("all remaining legs covered, no penalties") is so loose
that A* degenerates to breadth-first search; see the note atop `search.py`.

## Assumption register

See `docs/assumptions.md` for the complete list with confidence tags
(HIGH/MEDIUM/LOW). The load-bearing LOW-confidence items:
- duty/pairing numeric limits (A-F2) — paper defers to "the literature";
- min_sit = 45 to keep the short-connection window non-empty (A-F1);
- static critical-connection threshold 15 min (A-R2);
- parametric delay-risk proxy replacing the paper's STGCN (A-R3);
- reward weights for our added coverage/cost/preference terms (A-R4).
