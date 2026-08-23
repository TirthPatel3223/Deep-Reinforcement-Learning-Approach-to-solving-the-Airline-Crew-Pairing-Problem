# Deep Reinforcement Learning for the Airline Crew Pairing Problem

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
![Tests](https://img.shields.io/badge/tests-84%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-research%20code-lightgrey)
[![Live demo](https://img.shields.io/badge/live%20demo-github.io-2a78d6)](https://tirthpatel3223.github.io/Deep-Reinforcement-Learning-Approach-to-solving-the-Airline-Crew-Pairing-Problem/)

A transformer-based Deep Q-Network that **constructs airline crew pairings over a 31-day
month**, one flight leg at a time, on real GERAD/Quesnel benchmark instances. Every
scheduling rule — duty-hour limits, rest, legs per duty, time away from base, per-base
credit caps, crew availability, return-to-base reachability — is enforced inside the action
mask, so the agent is **feasible by construction**: it cannot emit an illegal schedule. The
reward is multi-objective (coverage, credit cost, schedule robustness, crew preferences),
and a single policy is trained to **generalize across perturbed instances** rather than being
re-solved per schedule.

**[Watch it solve a month, step by step](https://tirthpatel3223.github.io/Deep-Reinforcement-Learning-Approach-to-solving-the-Airline-Crew-Pairing-Problem/)** — an interactive demo of two
recorded searches and the training runs behind the numbers below.

<p align="center">
  <img src="docs/img/solution-cockpit.png" width="620" alt="Constructed cockpit-crew solution over the instance1 network: three crew bases (squares) and 23 outstations (dots), with each colored edge a flown connection.">
</p>
<p align="center"><em>A full month of cockpit-crew pairings constructed by the learned policy on a held-out
instance. Squares are crew bases, dots are outstations, each edge is a flown connection.</em></p>

---

## Table of contents

- [1. The problem](#1-the-problem)
- [2. Approach and contributions](#2-approach-and-contributions)
- [3. Method](#3-method)
- [4. Results](#4-results)
- [5. Repository layout](#5-repository-layout)
- [6. Getting started](#6-getting-started)
- [7. Usage](#7-usage)
- [8. Configuration](#8-configuration)
- [9. Visualization: demo site and live dashboard](#9-visualization-demo-site-and-live-dashboard)
- [10. Testing](#10-testing)
- [11. Reproducibility notes](#11-reproducibility-notes)
- [12. Limitations and roadmap](#12-limitations-and-roadmap)
- [13. Documentation map](#13-documentation-map)
- [14. References and data provenance](#14-references-and-data-provenance)

---

## 1. The problem

**Crew pairing** is the first and most expensive stage of airline crew scheduling. A
*pairing* is a legal multi-day tour of duty: a sequence of flight legs that starts and ends
at the same crew base, split into duties (workdays) separated by overnight layovers, obeying
a thick rulebook. The task is to cover every scheduled flight in the month with a set of
legal pairings at minimum credit cost — and, in practice, with enough slack in the tight
connections that a single delay does not cascade through the roster.

Crew cost is second only to fuel for most carriers, so single-digit percentage improvements
are worth millions. The classical solution method is **column generation over a set-partitioning
formulation**: enumerate (implicitly) an astronomically large pool of candidate pairings, then
solve a huge integer program. It is powerful and well understood, but it is expensive to build,
instance-specific, and optimizes cost with robustness bolted on afterwards.

This project takes the other route: **learn a construction policy**. The agent walks the
connection network, appending legs to an open pairing and closing it back at base, and it is
trained so the resulting solution is cheap, robust, and preference-aware — on a *distribution*
of schedules rather than a single one, so a perturbed month does not require re-solving from
scratch.

## 2. Approach and contributions

The work adapts Ding et al., *Aerospace* 2025, 12(5), 444 — a multi-agent RL model for
integrated aircraft routing and crew pairing — to a different setting. Deliberate departures
from the source paper:

| Source paper | This project |
|---|---|
| Aircraft agent + crew agent (integrated routing and pairing) | **Crew agent only**; "crew follows aircraft" approximated by a short-connection proxy |
| Daily/operational horizon (3-day schedules) | **31-day monthly horizon** (GERAD benchmark data) |
| Tabular Monte-Carlo control | **Transformer (ViT-style) Double/Dueling DQN** with prioritized replay |
| Retrained per instance | **One policy generalizing** across many perturbed instances, evaluated on a disjoint held-out split |
| STGCN delay prediction on proprietary data | **Flag-gated parametric delay-risk proxy** |
| Robustness-only objective | **Multi-objective reward**: coverage + credit cost + robustness + crew preferences |

The technical contributions of this repository:

1. **A sequential pairing-construction MDP.** Build one pairing at a time (`START` → `APPEND`\* →
   `CLOSE`) instead of the paper's flight-by-flight crew-assignment MDP. This concentrates credit
   assignment, keeps episodes at roughly `|legs| + |pairings|` steps, and maps cleanly onto a
   set-scoring transformer. The three granularities considered and the reasoning are in
   [`docs/mdp_design.md`](docs/mdp_design.md).
2. **All feasibility lives in the action mask.** The network never sees an illegal move, so no
   penalty term or repair heuristic is needed for legality. An independent re-checker verifies
   every finished pairing over random rollouts: **zero violations**.
3. **Generalization, not memorization.** Training runs over 40 perturbed variants of a base
   instance (time jitter, leg subsampling, availability/credit resampling, regenerated
   preferences) and is evaluated on 8 held-out variants whose seeds are never trained on.
4. **A multi-objective reward** with per-term weights and enable flags, so an ablation is a pure
   config edit.
5. **Deadheads as first-class actions** — crew riding as passengers to reposition, at half credit,
   with a per-pairing budget and a hop-bounded reachability guard.
6. **Q-guided inference-time search** (beam and anytime best-first) that reuses the trained value
   network as a heuristic, plus a **live dashboard** for training and a **published demo site**
   that animates a recorded solve leg by leg.

## 3. Method

### 3.1 The MDP

An episode is one instance (a 31-day flight network plus constraints and preferences) for one
crew class. The agent repeatedly opens a pairing at a base, extends it, and closes it back at
that base, until every leg is covered or no legal action remains.

**Actions** (a discrete set of at most `max_actions = 64` per step; token 0 is always `CLOSE`):

| Action | Meaning | Legal when |
|---|---|---|
| `START(leg)` | Open a new pairing with this leg | Leg uncovered, departs a base, base has crew availability that day and credit headroom |
| `APPEND(leg)` | Extend the open pairing (connection typed automatically as **short** / **sit** / **layover** by ground time) | Leg uncovered, departs the current airport in a legal buffer window, and every post-append accumulator stays inside its limit |
| `DEADHEAD(leg)` | Ride as a passenger to reposition | Pairing open, legal buffer window, deadhead budget not exhausted, half credit fits the base cap |
| `CLOSE` | Finish the pairing at its base | Current airport is the pairing base, TAFB above the minimum, at least one operated leg |

**Feasibility is the mask.** Connection-window legality, max flying time per duty, legs per
duty, duty span, duties per pairing, time away from base, per-base credit caps, per-base daily
crew availability (reduced by vacations), and a "can I still get home?" backward-DP reachability
check are all evaluated *before* an action is offered. A one-step viability lookahead further
prevents the agent from walking into dead ends. If an open pairing still ends up with no legal
continuation, it is discarded (its legs become uncoverable, its resources are refunded, and a
large strand penalty fires) and the episode continues.

**Observation.** A set of candidate-action tokens, not a fixed-size vector:

- `tokens` `[K, 30]` — one feature row per candidate action: action-type one-hot, departure and
  arrival airport IDs (embedded), base flags, day of month, time-of-day sine/cosine, block time,
  buffer to the previous leg, short/critical/NCC indicators, delay risk, post-append accumulator
  ratios (how full the duty and pairing would be), remaining base credit and availability,
  preference score, and a can-return-to-base flag.
- `mask` `[K]` — which of those actions are legal.
- `global` `[10]` — episode context: coverage so far, fraction of the horizon elapsed, open-pairing
  summary, per-base remaining credit and availability, crew-class id.

**Reward** (multi-objective, `gamma = 1` within an episode; all weights in
[`config/reward.yaml`](config/reward.yaml)):

| Term | Signal |
|---|---|
| Coverage | `+1.0` per covered leg; `-4.0` per leg still uncovered at episode end |
| Cost | `-0.15` per excess TAFB hour, `-0.5` per pairing opened, `-0.4` per deadhead flying hour |
| Robustness | `+0.5` for a short (same-aircraft proxy) connection; `-0.5` per static critical connection, or the paper's `(DAT - I - ID)^2` NCC penalty with CFA compensation when delay prediction is enabled |
| Preferences | `+0.3` scaled by the leg's preference score for the pairing's base |
| Strand penalty | `-8.0` when an open pairing is discarded |

### 3.2 The network

`models/vit_dqn.py` is a ViT-style encoder over the candidate set:

- Airport IDs are embedded; the remaining numeric features are projected to `d_model`.
- A learned context token (ViT's `[CLS]` role) carries the global features and is prepended.
- A `TransformerEncoder` (pre-norm, `depth 4`, `n_heads 4`, `d_model 192`, `d_ff 384`) lets every
  candidate attend to every other one — the right inductive bias for "is this the best next leg
  *given the other options and my current duty state*?"
- A **dueling** head scores each action token (value plus mean-centered advantage), pointer-style,
  so the network handles variable-size, permutation-equivariant action sets. Masked actions are
  set to `-inf`.

### 3.3 Training

Double DQN with a target network, prioritized experience replay, Huber loss, gradient clipping,
and mixed precision on CUDA. Each episode samples a training instance from the perturbed pool, so
the policy sees a new month every episode. Every 20 episodes the greedy policy is evaluated on
instances drawn from the held-out split; the best-by-eval-coverage checkpoint is kept as
`best.pt`. All hyperparameters live in [`config/train.yaml`](config/train.yaml).

Throughput on the reference machine (Windows 11, RTX 5070 Ti Laptop, 12 GB): about **8.3 s per
episode** at `d_model 192 / depth 4`; a CPU fallback with the smaller `d128 / depth 3` config runs
at about 25 s per episode. One episode on `instance1` is roughly **935 environment steps**, and
the mask keeps the branching factor small — about 56 legal actions on `START` steps, 3.8 on
`APPEND` steps, 11 on average.

### 3.4 Inference-time search

Greedy decoding takes `argmax Q` at each step. [`search.py`](search.py) adds two search modes that
reuse the trained network as a heuristic and batch all frontier evaluations per depth:

- **Beam search** — keep the `W` best partial constructions, expand the top `M` Q-ranked actions of
  each, and score frontiers by realized return plus `max_a Q(s', a)`.
- **Anytime best-first (A\*-style)** — a priority queue on `f = g + h` with `g` the realized return
  and `h` the network's `max Q`, seeded with a full greedy dive so the result is **never worse than
  greedy**; the search budget is pure upside.

The learned heuristic is *not* admissible, so this is best-first search with a learned heuristic,
not textbook-optimal A\*. The only admissible bound available here ("every remaining leg gets
covered with no penalties") is so loose that true A\* degenerates into breadth-first search over an
effectively unique-state graph. The module docstring says so explicitly.

## 4. Results

Full detail, including the per-seed breakdown and the run-by-run history, is in
[`docs/results.md`](docs/results.md).

### Headline

One policy per crew class, trained across 40 perturbed `instance1` variants, evaluated on the
**8 held-out variants** whose seeds were never trained on:

| Policy | Held-out mean coverage | Stranded pairings | Short connections | Critical connections |
|---|---|---|---|---|
| Cockpit (`runs/multi-cockpit`) | **0.629** | 15.9 | 52.6 | 85.0 |
| Cabin (`runs/multi-cabin`) | **0.658** | 13.3 | 54.6 | 90.4 |
| Random masked policy | 0.47 | ~55 | — | — |
| Single-instance policy, transferred | 0.528 | — | — | — |

Multi-instance training closes about **10 coverage points** of the single-instance transfer gap,
and the train-versus-held-out coverage gap at plateau is **0.00 to 0.05** — the policy is not
memorizing a schedule. Cabin outscores cockpit with the same architecture and a config-only
difference (looser duty limits admit more feasible continuations). **Zero feasibility violations**
in either case, by construction.

![Training curves: leg coverage on training and held-out instances across 500 episodes for the cockpit and cabin policies](docs/img/training-curves.png)

### Robustness against the reference solution

The GERAD instances ship a reference solution (`initialSolution.in`) produced by a classical cost
optimizer. Measured with our own connection classifiers, on pristine `instance1`:

| Metric | Learned policy (held-out mean) | GERAD reference |
|---|---|---|
| Short (robust) connections | **~53** | 10 |
| Critical (fragile) connections | **85** | 310 |
| Coverage | 0.63 | 1.00 (uses deadheads throughout) |

The reference covers roughly 1.6 times as many legs, but even *per covered leg* its
critical-connection rate is about **2.3 times** the policy's. That is the honest headline: the
learned solutions are markedly more delay-resilient than a pure cost optimizer's, and the trade is
raw coverage.

### Why coverage is not 100 percent

A terminal-state autopsy of greedy rollouts (cockpit `best.pt`, seeds 0 and 42) attributes the
250-290 uncovered legs as follows:

- **~52 percent** depart non-base airports and were orphaned once their feeder legs got covered by
  pairings routed elsewhere — reachable only by deadheading, which the headline runs did not model.
- **~20 percent** depart a base whose availability is exhausted (40 of 93 base-day cells hit zero).
- **~25 percent** are blocked by the stranding guard on a thinned-out remaining network.
- **Credit caps never bind** (BASE2 peaked at 1022 of 1279 hours).

Ranked levers from that evidence: (1) deadhead actions, (2) crew-availability slack, (3)
inference-time search, (4) a longer exploration schedule.

### Inference-time search lift

Beam 8x4 against greedy decoding on held-out seeds:

| Seed | Greedy | Beam 8x4 |
|---|---|---|
| 42 | 0.612 | **0.651** |
| 45 | 0.613 | **0.647** |
| 0 | 0.687 | 0.687 (tie) |

About **+4 coverage points** for roughly 3x the wall clock (9 s versus 3 s per instance) — no
retraining involved.

### Verification

| Check | Status |
|---|---|
| Loader schema tests (spec sections 2-4 plus real instances 1-7) | 19 tests pass |
| Generator ports against the original C++ semantics | 6 tests pass |
| Masking rule unit tests (buffer windows, duty and pairing limits, deadhead legality) | 17 tests pass |
| Feasibility invariant over random rollouts, independent re-checker, both crew classes, delay on and off | **0 violations** |
| Reward unit tests including NCC on/off and CFA compensation paths | 14 tests pass |
| Model, replay buffer, and end-to-end training smoke | 5 tests pass |
| Dashboard tailer and API | 4 tests pass |

### Deadhead extension: status

Deadheads are fully implemented in the environment, mask, reward, dashboard and feasibility
verifier (half credit, at most 4 per pairing, at least one operated leg required to close, and a
`max_reach_hops = 3` bound on the reachability guard chosen by a deterministic sweep). The two
retraining runs (`runs/dh-cockpit`, `runs/dh-cabin`) reached held-out eval coverage of **0.640** and
**0.643** before being stopped at episode 414 of 700, so they have no final held-out evaluation and
the headline table above still reports the pre-deadhead runs. Treat the deadhead numbers as an
extension in progress, not a finished result.

## 5. Repository layout

```
crew_rl/
├── config/                 All tunable knobs (YAML). Nothing hard-coded in source.
│   ├── constraints.yaml      Feasibility thresholds, deadhead rules, robustness cutoffs
│   ├── reward.yaml           Reward weights and per-term enable flags
│   ├── model.yaml            ViT-DQN architecture size
│   └── train.yaml            Training hyperparameters and the perturbation config
│
├── data/                   Reading and generating instances
│   ├── schemas.py            Typed dataclasses for every input file
│   ├── loader.py             Fail-loud parsers for the GERAD file formats
│   ├── generators.py         Python ports of the GERAD C++ preference/vacation generators
│   └── synth_perturb.py      Derive many training instances from one base instance
│
├── env/                    The MDP
│   ├── crew_pairing_env.py   Environment: observations, transitions, event emission
│   ├── masking.py            Feasibility rules and duty/pairing accumulators
│   ├── reward.py             Multi-objective reward composition
│   └── delay_risk.py         Flag-gated delay-risk proxy (stands in for the paper's STGCN)
│
├── models/
│   ├── vit_dqn.py            Transformer Q-network (masked, dueling, pointer-style)
│   └── replay_buffer.py      Prioritized experience replay
│
├── train.py                Double-DQN training loop (main entry point)
├── evaluate.py             Held-out evaluation and reference-solution comparison
├── demo.py                 Live inference showcase on a fresh, unseen instance
├── search.py               Q-guided beam and anytime best-first search
├── utils.py                Config loading, seeding, device selection, JSONL event log
│
├── viz/
│   ├── build_site.py         Bakes selected runs into the demo site's data bundle
│   ├── site/                 The deployable demo site: static HTML/CSS/JS + recordings
│   └── dashboard/            Local live training and replay dashboard
│       ├── server.py           FastAPI server (tails the event log, runs local solves)
│       ├── replay.py           Event-log parsing helpers
│       ├── export.py           Headless PNG/GIF/MP4 export
│       └── static/             Browser client (vanilla JS, no build step)
│
├── tests/                  pytest suite (84 tests)
├── docs/                   Codebase guide, paper notes, MDP design, assumptions, results
└── runs/                   Training output, created at runtime (not tracked in git)
```

## 6. Getting started

### Requirements

Python 3.11 or newer, and the packages in [`requirements.txt`](requirements.txt): PyTorch 2.2+
(CUDA optional — the device is auto-detected with a CPU fallback), NumPy, PyYAML, TensorBoard,
FastAPI and uvicorn for the dashboard, matplotlib and Pillow for figure export, pytest.

```bash
git clone https://github.com/TirthPatel3223/Deep-Reinforcement-Learning-Approach-to-solving-the-Airline-Crew-Pairing-Problem.git
cd Deep-Reinforcement-Learning-Approach-to-solving-the-Airline-Crew-Pairing-Problem
python -m venv .venv && . .venv/Scripts/activate     # Windows; use bin/activate on Linux/macOS
pip install -r requirements.txt
```

### Instance data

The benchmark instances are **not redistributed in this repository**. They are the GERAD/Quesnel
monthly crew-pairing instances (`instance1` through `instance7`), each a directory of CSV files
plus a reference solution. Place the extracted instance directories alongside the repository —
the default `data_root: ".."` in `config/train.yaml` expects:

```
<parent>/
├── crew_rl/            this repository
├── instance1/
│   └── instance1/      listOfBases.csv, day_1.csv … day_31.csv, credit_constrains.csv,
│                       crew_avail_const.csv, initialSolution.in, solution_0, …
└── instance2/ …
```

Point `data_root` somewhere else if you prefer a different layout. The loader handles the
real-world quirks of these files (both `listOfBases.csv` header spellings, `#`-prefixed day-file
headers, the two credit-file layouts, stale carry-out leg references); each quirk is
cross-referenced to a numbered note in [`docs/assumptions.md`](docs/assumptions.md).

Preference and vacation files are not shipped with the instances, so they are regenerated in
seeded Python by faithful ports of the original GERAD C++ generators
([`data/generators.py`](data/generators.py)).

Instance sizes as parsed by the loader:

| Instance | Legs | Airports | Bases | Reference pairings |
|---|---|---|---|---|
| instance1 | 1,013 | 26 | 3 | 172 |
| instance2 | 1,500 | 35 | 3 | 303 |
| instance3 | 1,855 | 41 | 3 | 274 |
| instance4 | 5,613 | 49 | 3 | 1,079 |
| instance5 | 5,743 | 34 | 3 | 1,497 |
| instance6 | 5,886 | 52 | 3 | 1,187 |
| instance7 | 7,766 | 54 | 3 | 1,648 |

### Smoke test

```bash
pytest tests -q                       # 84 tests, roughly 15 seconds
python train.py --overfit --episodes 80 --run-name sanity
```

The overfit run trains on a single pristine instance; coverage should climb well clear of the
0.47 random-policy baseline within a few dozen episodes.

## 7. Usage

Run everything from the repository root.

```bash
# Train a policy (defaults come from config/train.yaml)
python train.py --crew-class cockpit --run-name my-cockpit
python train.py --crew-class cabin   --run-name my-cabin
python train.py --resume runs/my-cockpit        # continue a run (not while it is still running)

# Watch training live, in a second terminal
python -m viz.dashboard.server --port 8000      # then open http://127.0.0.1:8000
tensorboard --logdir runs                       # or TensorBoard

# Rebuild the public demo site's recordings from runs/ (see section 9)
python -m viz.build_site

# Evaluate the best checkpoint on the held-out split and compare to the reference solution
python evaluate.py --checkpoint runs/my-cockpit/best.pt
python evaluate.py --checkpoint runs/my-cockpit/best.pt --beam 8 --branch 4

# Live inference on a brand-new, unseen instance (any seed above 48 is outside both splits)
python demo.py --checkpoint runs/my-cockpit/best.pt --seed 101
python demo.py --checkpoint runs/my-cabin/best.pt --crew-class cabin --seed 202 --delay 0.05

# Export figures (PNG always; GIF via Pillow; MP4 needs ffmpeg)
python -m viz.dashboard.export --run runs/my-cockpit --tag best --gif
```

Each run writes to `runs/<run-name>/`: `events.jsonl` (the append-only event stream the dashboard
tails), `best.pt` and `last.pt`, a snapshot of the four config files actually used, TensorBoard
scalars under `tb/`, `evaluation.json` once `evaluate.py` has run, and any exports under `export/`.

## 8. Configuration

Nothing operational is hard-coded; the four YAML files under `config/` are the interface, and every
value carries a source citation and a HIGH/MEDIUM/LOW confidence tag in a comment. A knob-by-knob
table is in [section 6 of the codebase guide](docs/CODEBASE.md#6-configuration-reference).

| File | Controls | Retrain needed after a change? |
|---|---|---|
| `constraints.yaml` | Connection windows, per-crew-class duty and pairing limits, deadhead rules, base-constraint toggles, robustness thresholds | Only if the observation changes |
| `reward.yaml` | Every reward weight, per-term enable flags, the `use_delay_prediction` master toggle | To *learn against* a new reward, yes; to *evaluate* one, no |
| `model.yaml` | `d_model`, `depth`, `n_heads`, `d_ff`, embedding size, dropout | Yes |
| `train.yaml` | Device, crew class, instances, perturbation ranges and split sizes, all DQN hyperparameters, epsilon and PER schedules, eval and checkpoint cadence | n/a |

Ablations are therefore pure config edits: flip `robustness.enabled` off, or set
`use_delay_prediction: true` to switch the robustness term from the static critical-connection
penalty to the paper's delay-aware NCC formulation.

## 9. Visualization: demo site and live dashboard

There are two front ends over the same rendering code. They differ in where the data comes from.

### The public demo site (`viz/site/`) — deployed, no backend

**[https://tirthpatel3223.github.io/Deep-Reinforcement-Learning-Approach-to-solving-the-Airline-Crew-Pairing-Problem/](https://tirthpatel3223.github.io/Deep-Reinforcement-Learning-Approach-to-solving-the-Airline-Crew-Pairing-Problem/)**

A single static page: HTML, CSS, one JavaScript file, and pre-recorded JSON. It makes no API
calls, runs no model in the browser, and never contacts a training machine — everything it shows
was recorded offline and baked in. Four recordings ship with it:

| Recording | What it is |
|---|---|
| Cockpit policy, 500 episodes | The training run behind the cockpit numbers, with its best and final episode traces (the page opens here) |
| Cabin policy, 500 episodes | The same for the cabin policy |
| Cockpit crew, beam search | A recorded solve of an unseen instance, 883 decisions, final coverage 0.664 |
| Cabin crew, best-first search | A recorded solve of an unseen instance, 936 decisions, final coverage 0.687 |

The page opens on a training run, showing the finished month with every connection already
drawn; Play rewinds to the first decision and replays the construction, and it can be paused,
scrubbed, stepped with the arrow keys, or skipped back to the finished solution. As a solve
replays, the panels show the agent's top actions by Q-value at that step, the running counters,
per-base credit, and the reward breakdown of the step just taken. Clicking any connection in the network opens the flight: route, times, block
time, the pairing that operates it, how it joined, and any deadhead riders. Training recordings
swap the decision panel for the coverage, reward, reward-component and loss/epsilon charts.

**Rebuilding and redeploying.** Recordings come from `demo.py` runs under `runs/`:

```bash
python demo.py --checkpoint runs/my-cockpit/best.pt --seed 9078 --search beam --delay 0
python -m viz.build_site        # rebuilds viz/site/data/*.json from the runs named in SHOWS
git add viz/site && git commit -m "chore: refresh demo recordings" && git push
```

Pick which runs ship by editing `SHOWS` at the top of [`viz/build_site.py`](viz/build_site.py).
The bundle drops the local checkpoint path, keeps only the counters the page renders, and rounds
floats; the four recordings total about 2.5 MB on disk and roughly 190 KB over the wire once the
host gzips them. Pushing to `main` with changes under `viz/site/` triggers
[`.github/workflows/pages.yml`](.github/workflows/pages.yml), which publishes the folder to
GitHub Pages. Because the site is plain static files, any other static host (Netlify, Vercel,
Cloudflare Pages, S3) works the same way: serve `viz/site/` as the document root.

### The local dashboard (`viz/dashboard/`) — for your own training

```bash
python -m viz.dashboard.server --port 8000        # http://127.0.0.1:8000
```

A FastAPI server that tails the trainer's JSONL event stream by byte offset, so rendering never
blocks training. This one is **not** deployable and is not meant to be: it reads your `runs/`
directory and can launch a solve as a local subprocess.

- **Live mode** tails the newest run while it trains: the network graph animates as pairings are
  built, alongside the coverage, reward, reward-component and loss/epsilon charts, credit gauges,
  and episode counters.
- **Replay mode** scrubs any dumped episode step by step with per-step reward breakdowns.
- **New instance and solve** generates a fresh unseen instance and solves it with greedy, beam or
  best-first search, streaming the decisions live. This is the feature that needs a checkpoint and
  a local Python process, and it is exactly what the deployed site replaces with recordings.
- `viz/dashboard/export.py` renders the same graph headlessly to PNG, GIF or MP4 for papers and
  slides.

<p align="center">
  <img src="docs/img/construction-cockpit.gif" width="520" alt="Animated export of the cockpit policy constructing a month of pairings, connection by connection, across the instance1 network.">
</p>
<p align="center"><em>Headless export of one episode: the cockpit policy building a month of pairings,
connection by connection.</em></p>

## 10. Testing

```bash
pytest tests -q       # 84 tests
```

| File | What it guards |
|---|---|
| `test_loader.py` | Every GERAD file format parses; malformed input raises `SchemaError`; the real instances load |
| `test_generators.py` | Vacation and preference ports match the C++ semantics; perturbation is valid and deterministic |
| `test_masking.py` | Buffer windows, duty and pairing limits, deadhead legality, return reachability |
| `test_env_invariants.py` | **The feasibility invariant** — an independent re-checker confirms every finished pairing over random rollouts is legal, including the half-credit deadhead ledger |
| `test_reward.py` | Each reward term fires exactly when it should, including delay on/off and deadhead-cost paths |
| `test_smoke_train.py` | The Q-network masks invalid actions and survives all-masked terminals; the buffer round-trips; a tiny end-to-end run checkpoints |
| `test_search.py` | `env.clone()` is genuinely independent; beam search stays feasible |
| `test_dashboard.py` | The JSONL tailer handles partial lines and offsets; the API elides replays and blocks path traversal |

The feasibility invariant is the load-bearing test. Because *all* legality lives in the mask, any
rule bug surfaces as a random rollout constructing an illegal pairing, which the independent
verifier catches.

## 11. Reproducibility notes

- Every run snapshots the four config files it used into `runs/<run>/config/`, so a result can
  always be traced back to its exact settings.
- Seeds are set for Python, NumPy and PyTorch; perturbation splits are derived deterministically
  from the base instance and the seed lists, and the held-out seeds are never trained on.
- **CUDA attention-backend selection is non-deterministic across process launches** (deterministic
  within one process). Identical inputs produced different greedy rollouts depending on which SDPA
  backend PyTorch chose at import time, because tiny floating-point differences flip Q-value
  tie-breaks and cascade into entirely different trajectories. Any diagnostic that compares
  configurations on a frozen checkpoint must call `utils.pin_inference_determinism()` first —
  `evaluate.py`, `demo.py` and the dashboard solve endpoint do. This is documented as assumption
  A-M4.
- Resuming a run while the original process is still alive double-writes the event log. Stop the
  first process before `--resume`.

## 12. Limitations and roadmap

Honest boundaries of the current system:

- **Coverage plateaus around 0.60-0.66.** The autopsy in section 4 explains where the missing legs
  go. Exploration is the most immediate suspect: in the headline runs epsilon reached its 0.05
  floor by roughly episode 45 (the decay is per environment step), so most of training ran nearly
  greedy. The epsilon schedule has since been lengthened to 150k steps, but the long runs against
  that schedule are the ones that were cut short.
- **Deadhead runs are unfinished.** See section 4; the mechanism is implemented and tested, but the
  final held-out numbers are not in.
- **The crew classes are a modelling construct.** The GERAD instances describe one anonymous crew
  group; cockpit and cabin are two parameterizations over the same network, with the cabin limits
  set looser per common industry practice. They are placeholders for ablation, not calibrated to
  any airline.
- **Several numeric limits are reconstructed.** The source paper defers duty and pairing limits to
  "the literature" without values. Every such choice is tagged LOW confidence in
  [`docs/assumptions.md`](docs/assumptions.md); the load-bearing ones are the duty/pairing limits,
  `min_sit = 45`, the 15-minute static critical-connection threshold, the parametric delay proxy,
  and the weights of the reward terms this project added.
- **Jumpseat capacity is unmodeled** — any number of pairings may deadhead the same leg.
- **Action-space truncation.** At most `max_actions - 1` candidates are offered per step, the
  earliest-departing ones first. This binds mainly on `START` steps, where the ordering mirrors the
  paper's departure-time traversal.

Next steps, in the order the evidence supports: finish the deadhead runs against the longer epsilon
schedule; add availability slack (the instances ship a `crew_avail_const_avg.csv` and scenario rows
that are currently unused); make inference-time search the default at evaluation; then scale to
`instance2` through `instance7` for cross-network generalization, which is a one-line change to
`instances:` in `config/train.yaml`.

## 13. Documentation map

| Document | Contents |
|---|---|
| [`docs/CODEBASE.md`](docs/CODEBASE.md) | **The complete guide.** File-by-file reference, end-to-end data flow, full configuration reference, command cookbook, extension recipes, glossary |
| [`docs/mdp_design.md`](docs/mdp_design.md) | Why sequential pairing construction; the token schema; action semantics; the stranding guard; deadhead rules |
| [`docs/paper_notes.md`](docs/paper_notes.md) | Verbatim extraction of the source paper's equations and rules, each confidence-tagged |
| [`docs/assumptions.md`](docs/assumptions.md) | Every modelling assumption with a HIGH/MEDIUM/LOW tag, grouped as data, feasibility, reward and MDP |
| [`docs/results.md`](docs/results.md) | Measured results: training curves, held-out coverage, baseline comparison, coverage diagnosis, search gains |
| [`docs/presentation_context.md`](docs/presentation_context.md) | A talk-ready narrative of the project with every number in one place |

Every modelling choice is traceable: rules taken from the paper are cited in `paper_notes.md`, and
choices made here are logged with confidence levels in `assumptions.md`.

## 14. References and data provenance

**Source paper.** Ding, C.; Guo, Y.; Jiang, J.; Wei, W.; Wu, W. *Aircraft Routing and Crew Pairing
Solutions: Robust Integrated Model Based on Multi-Agent Reinforcement Learning.* Aerospace 2025,
12(5), 444. <https://doi.org/10.3390/aerospace12050444>

**Benchmark data.** The monthly crew-pairing instances and their constraint generators are the
GERAD/Quesnel benchmark set (Quesnel, Desaulniers and Soumis), distributed by GERAD together with
the C++ generators `preferredVacations.cpp`, `EmployeeLegPreferences.cpp`, `credit_constraints.cpp`
and `crew_availability_constraints.cpp`. The instance files are **not** included in this repository;
obtain them from the original distribution and place them as described in section 6. The generator
ports in `data/generators.py` reproduce the published C++ logic in seeded Python.

**Code.** Research code, released for academic and non-commercial use. If you build on it, please
cite the source paper above and link back to this repository.
