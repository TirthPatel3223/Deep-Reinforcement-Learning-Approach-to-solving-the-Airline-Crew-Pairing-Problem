# crew_rl — Codebase Guide

A complete map of the repository: what every file is, what it does, how the
pieces connect, and how to run and extend the system. If you are new here, read
§1–§3 first, then jump to whatever subsystem you need in §5.

- **What this project is** — §1
- **Mental model in one page** — §2
- **Directory map** — §3
- **End-to-end data flow** — §4
- **File-by-file reference** — §5
- **Configuration reference (every knob)** — §6
- **Command cookbook (how to run everything)** — §7
- **Testing** — §8
- **How to extend the system** — §9
- **Glossary** — §10
- **Companion docs** — §11

---

## 1. What this project is

`crew_rl` builds **airline crew pairings** over a **31-day month** with
**reinforcement learning**. A *pairing* is a legal sequence of flight legs a
crew flies starting and ending at their home base; the goal is to cover the
month's flights with feasible, robust, low-cost pairings.

It adapts Ding et al., *Aerospace* 2025 (12, 444) — "Robust Integrated ARP and
CPP via Multi-Agent RL" — to a new setting, with these deliberate changes
(the paper's approach → ours):

| Paper | This project |
|---|---|
| Aircraft + crew agents (integrated routing & pairing) | **Crew agent only**; "crew follows aircraft" approximated by a short-connection proxy |
| Daily/operational horizon (3-day schedules) | **31-day monthly** horizon (GERAD data) |
| Tabular Monte-Carlo control | **Transformer (ViT-style) Double/Dueling DQN** with prioritized replay |
| Retrain per instance | **One policy that generalizes** across many perturbed instances |
| STGCN delay prediction on proprietary data | **Flag-gated parametric delay-risk proxy** |
| Robustness-only objective | **Multi-objective reward**: coverage + cost + robustness + preferences |

Every equation and rule taken from the paper is transcribed with a confidence
tag in [`docs/paper_notes.md`](paper_notes.md); every modelling choice we made
ourselves is logged in [`docs/assumptions.md`](assumptions.md).

## 2. Mental model in one page

The problem is framed as **sequential pairing construction**. The agent builds
one pairing at a time; at each step it either **appends** the next feasible leg
to the open pairing, **deadheads** (rides a leg as a passenger to reposition),
or **closes** the pairing at its base. When no pairing is open, the step
**starts** a new one from a base. Every legality rule lives in an **action
mask**, so the agent can only ever pick feasible actions — feasibility is a
property of the environment, not something the network must learn.

The decision-maker is a **transformer**. Each candidate action (leg or "close")
is turned into a feature **token**; the transformer scores every token; the
agent takes the highest-Q unmasked action (ε-greedy during training). The
network is trained by **Double DQN** with a dueling head and prioritized replay.

One **policy per crew class** (cockpit, cabin) is trained across **many
perturbed variants** of a base instance so it generalizes to unseen months
rather than memorizing one. Training streams a JSONL **event log** that a
**live web dashboard** tails to animate the network graph and plot metrics.

```
CSV instance ──▶ loader ──▶ Instance ──▶ perturb (N variants) ──▶ env
                                                                    │  observation = {tokens, mask, global}
                                                                    ▼
                                          ViT-DQN ◀── replay buffer ◀── (s,a,r,s')
                                              │  Q per action
                                              ▼
                                          ε-greedy / argmax / beam search
                                              │  action
                                              ▼
                            env.step ──▶ reward + next obs + JSONL events
                                              │
                                              ▼
                                     dashboard (live + replay)
```

## 3. Directory map

```
crew_rl/
├── README.md              Project front page: problem, method, results, usage
├── requirements.txt       Python dependencies
│
├── config/                All tunable knobs (YAML). Nothing hard-coded in source.
│   ├── constraints.yaml     Feasibility thresholds (duty/pairing limits, deadhead rules)
│   ├── reward.yaml          Reward term weights + on/off flags
│   ├── model.yaml           ViT-DQN architecture size
│   └── train.yaml           Training hyperparameters + perturbation config
│
├── data/                  Reading and generating instances
│   ├── schemas.py           Typed dataclasses for every input file
│   ├── loader.py            Fail-loud parsers for the GERAD file formats
│   ├── generators.py        Python ports of the GERAD C++ generators
│   └── synth_perturb.py     Derive many training instances from one base
│
├── env/                   The MDP: state, actions, transitions, reward
│   ├── crew_pairing_env.py  The environment (observation, step, masking hooks)
│   ├── masking.py           Feasibility rules + duty/pairing accumulators
│   ├── reward.py            Multi-objective reward composition
│   └── delay_risk.py        Flag-gated delay-risk proxy (paper's NCC input)
│
├── models/                The neural network and its memory
│   ├── vit_dqn.py           Transformer Q-network (masked, dueling, pointer-style)
│   └── replay_buffer.py     Prioritized experience replay
│
├── train.py               Training loop (Double DQN) — main entry point
├── evaluate.py            Held-out evaluation + baseline comparison
├── demo.py                Live inference showcase on a fresh instance
├── search.py              Q-guided beam search (better inference than greedy)
├── utils.py               Config loading, seeding, device pick, JSONL event log
│
├── viz/                   Visualization
│   ├── build_site.py        Bakes selected runs into viz/site/data/*.json
│   ├── site/                Deployable static demo site (no backend; see §5.7)
│   │   ├── index.html  app.js  style.css
│   │   └── data/            Committed recordings served by GitHub Pages
│   └── dashboard/           Local live training + replay dashboard
│       ├── server.py          FastAPI server (tails the event log)
│       ├── replay.py          Event-log parsing helpers
│       ├── export.py          Headless PNG/GIF/MP4 export for the paper
│       └── static/            Browser client (vanilla JS, no build step)
│           ├── index.html
│           ├── app.js
│           └── style.css
│
├── scripts/
│   └── build_generators.sh  Compile the original C++ generators (optional)
│
├── tests/                 pytest suite (84 tests)
│   ├── conftest.py          Shared fixtures (loads real instance1)
│   ├── test_loader.py       Schema parsing
│   ├── test_generators.py   Generator ports + perturbation
│   ├── test_masking.py      Feasibility rules (incl. deadheads)
│   ├── test_env_invariants.py  Feasibility invariant over random rollouts
│   ├── test_reward.py       Reward terms (incl. delay ON/OFF, deadheads)
│   ├── test_smoke_train.py  Model + buffer + tiny end-to-end training
│   ├── test_search.py       env.clone() + beam search
│   └── test_dashboard.py    Event tailer + API
│
├── docs/                  This guide and its companions (see §11)
│
└── runs/                  Training output (created at runtime; not in git)
    └── <run-name>/
        ├── events.jsonl     Append-only event stream (dashboard reads this)
        ├── best.pt          Best-by-eval-coverage checkpoint
        ├── last.pt          Latest checkpoint (for --resume)
        ├── config/          Snapshot of the 4 YAML files used for this run
        ├── tb/              TensorBoard scalars
        ├── evaluation.json  Written by evaluate.py
        └── export/          PNG/GIF from viz/dashboard/export.py
```

## 4. End-to-end data flow

This is the life of one training run, following the data:

1. **Load.** `data/loader.load_instance(dir)` reads the GERAD CSVs
   (`listOfBases.csv`, `day_1.csv … day_31.csv`, credit/availability tables,
   `initialSolution.in`, `solution_0`) into a single `data/schemas.Instance`
   dataclass. Times are normalized to "horizon minutes" since 2000-01-01.

2. **Generate preferences.** If preference/vacation files are absent (they are,
   for these instances), `data/generators.py` synthesizes them from the GERAD
   C++ generator logic (ported to seeded Python).

3. **Perturb.** `data/synth_perturb.perturb(base, seed)` derives a fresh
   instance: jittered leg times, subsampled legs, resampled availability/credit,
   regenerated preferences. `make_splits` gives disjoint train/eval seed lists.
   Each episode samples a training instance so the policy sees variety.

4. **Environment.** `env/crew_pairing_env.CrewPairingEnv` wraps one instance +
   one crew class. `reset()` returns the first observation:
   - `tokens` `[K, F]` — one feature row per candidate action (row 0 = CLOSE),
   - `mask` `[K]` — which actions are legal (all §5 rules, via `env/masking.py`),
   - `global` `[G]` — episode-level context (coverage, credit/availability, …).

5. **Decide.** `models/vit_dqn.ViTDQN` embeds airport IDs, projects the numeric
   features, runs a transformer encoder over the token set plus a context token,
   and emits a Q-value per action with a dueling head; masked actions get −∞.
   Training picks ε-greedy over valid actions; inference picks argmax (or beam).

6. **Step.** `env.step(action)` appends/deadheads/closes/starts, updates all
   accumulators (duty time, legs, credit used, availability consumed), computes
   the reward via `env/reward.py`, and returns `(next_obs, reward, done, info)`.
   It also appends structured **events** (start/append/close/strand) used by the
   dashboard's replay.

7. **Learn.** `train.py` stores `(s, a, r, s')` in
   `models/replay_buffer.PrioritizedReplayBuffer`, samples prioritized batches,
   and takes Double-DQN gradient steps (online net selects the next action, the
   target net evaluates it; Huber loss; gradient clipping).

8. **Log.** Every episode and periodic eval emits a line to
   `runs/<run>/events.jsonl` via `utils.EventLog`, plus TensorBoard scalars.
   Periodically a full greedy episode is dumped as a `replay` event.

9. **Visualize.** `viz/dashboard/server.py` tails `events.jsonl`; the browser
   client (`static/app.js`) polls it and animates the network graph and charts.

10. **Evaluate.** After training, `evaluate.py` runs the best checkpoint on the
    held-out split (greedy or beam search) and compares to the
    `initialSolution.in` baseline, writing `evaluation.json`.

## 5. File-by-file reference

### 5.1 `config/` — all tunable knobs

Plain YAML, loaded by `utils.load_yaml`. Every run snapshots these four files
into `runs/<run>/config/`. Full knob-by-knob table in §6.

- **`constraints.yaml`** — feasibility thresholds: connection buffer windows
  (min turn / sit / layover), per-crew-class duty & pairing limits, deadhead
  rules, and which base constraints (credit caps, availability, vacations) are
  hard. Every value carries a source citation and confidence tag in a comment.
- **`reward.yaml`** — the multi-objective reward: each of coverage / cost /
  robustness / preferences has a weight and an `enabled` flag; `penalties` and
  the master `use_delay_prediction` toggle live here too. Ablations are pure
  edits to this file.
- **`model.yaml`** — ViT-DQN size: `d_model`, `depth`, `n_heads`, `d_ff`,
  `airport_dim`, `dropout`, `max_airports`.
- **`train.yaml`** — everything about a training run: device, crew class,
  which base instances, the perturbation config, DQN hyperparameters, ε and
  prioritized-replay schedules, eval/checkpoint cadence.

### 5.2 `data/` — reading and generating instances

- **`schemas.py`** *(dataclasses, no logic)* — the typed shapes of every input:
  `Airport`, `Leg`, `CreditConstraint`, `CrewAvailability`, `Pairing`,
  `Vacation`, `LegPreference`, and the top-level `Instance` that bundles them.
  `to_horizon_minutes(date, time)` converts a timestamp to minutes since
  2000-01-01 (the single monotone time axis). `SchemaError` is raised on any
  malformed input. `Instance.legs_sorted()` returns legs in departure order.

- **`loader.py`** *(the input contract)* — one fail-loud parser per file type,
  each validating the documented schema and raising `SchemaError` with
  file+line context on mismatch. `load_instance(dir)` orchestrates them into an
  `Instance`. Handles the quirks the real data actually has (both header
  spellings, `#`-prefixed headers, two credit-file layouts, stale carry-out leg
  references) — each quirk is cross-referenced to an `A-D*` note in
  `assumptions.md`. `strip_leg_ref` unwraps the `PAL_`/`TDH_` activity prefixes
  used in the solution files.

- **`generators.py`** *(faithful C++ ports)* — `generate_vacations` and
  `generate_preferences` reproduce the GERAD `preferredVacations.cpp` and
  `EmployeeLegPreferences.cpp` logic exactly (including their RNG quirks and the
  base-file-order employee numbering), but seeded for reproducibility. Used when
  the shipped instances lack preference/vacation files (they do).

- **`synth_perturb.py`** *(generalization engine)* — `PerturbConfig` holds the
  jitter/subsample/resample ranges and the train/eval split sizes.
  `perturb(base, seed, cfg)` returns a validity-preserving variant (seed 0 =
  pristine base). `make_splits(base, cfg)` returns disjoint `(train, eval)` seed
  lists so the held-out set is never trained on.

### 5.3 `env/` — the MDP

- **`crew_pairing_env.py`** *(the environment; largest file)* —
  `CrewPairingEnv` is a Gymnasium-style env over one instance + one crew class.
  Key surface:
  - `reset() -> obs`, `step(action) -> (obs, reward, done, info)`.
  - Observation builders: `_build_obs`, `_leg_token` (per-action features),
    `_global_features`. The token feature layout is the module constant
    `TOKEN_FEATURES` (and `N_TOKEN_FEATURES`); global layout is
    `GLOBAL_FEATURES`. **If you change these, retrain** — the network's input
    dimension changes.
  - Candidate enumeration: `_start_candidates`, `_append_candidates` (these
    apply the mask — credit, availability, duty legality, deadhead budget,
    return-reachability, and a 1-step `_viable` lookahead that prevents
    stranding).
  - Mutations: `_do_start`, `_do_append` (handles the `deadhead` flag),
    `_do_close`, `_do_strand`, each keeping the credit/availability ledgers and
    `EpisodeStats` consistent.
  - `clone()` — a cheap copy (shares instance-static structures, copies mutable
    state) used by beam search; clones don't record events.
  - Emits `start/append/close/strand` events for the dashboard replay.
  - Produces `FinishedPairing` records and an episode `summary` dict.

- **`masking.py`** *(the rulebook)* — pure feasibility logic, no RL:
  - `ConstraintParams` — the numeric thresholds for one crew class, built from
    `constraints.yaml` by `from_config`.
  - `ConnType` — SIT / SHORT / LAYOVER / INFEASIBLE; `classify_connection`
    buckets a buffer into one of them.
  - `PairingState` — the running accumulators of an open pairing (duty flying
    time, legs, span, duties, TAFB, deadhead count, operated count).
  - `check_append` (is this leg legal to append, as operated or deadhead?),
    `apply_append` (commit it), `can_close` (legal to end here?).
  - `ReturnReachability` — a backward DP over the connection graph answering
    "from this leg, can the crew still get home to base?" — the sound part of
    the stranding guard.

- **`reward.py`** *(the objective)* — `RewardComputer` composes the multi-part
  reward from `reward.yaml`. One method per event: `on_start`, `on_append`
  (coverage + robustness + preference), `on_deadhead` (cost only), `on_close`
  (excess-TAFB cost), `on_strand` (penalty), `on_terminal` (uncovered penalty).
  `RewardBreakdown` carries the per-term split (coverage/cost/robustness/
  preference/penalty) so the dashboard can chart components. Implements the
  paper's robustness terms faithfully: short-connection reward ρ, static
  critical-connection penalty, and NCC penalty `(DAT − I − ID)²` with CFA
  compensation when delay prediction is on.

- **`delay_risk.py`** *(flag-gated)* — replaces the paper's STGCN with a
  parametric proxy. `DelayRiskModel.dat(leg)` predicts an arrival delay from
  airport congestion, time-of-day, and duration. `compute_id_threshold`
  computes the paper's P95 `ID` cutoff over the instance. Only used when
  `use_delay_prediction: true`.

### 5.4 `models/` — network and memory

- **`vit_dqn.py`** *(the function approximator)* — `ViTDQN` tokenizes the state
  (embeds the two airport-ID columns, projects the rest), prepends a learned
  context token from the global features, runs a `TransformerEncoder`, and
  scores each action token with a **dueling** head (value + advantage), masking
  invalid actions to −∞. Handles variable-size, permutation-equivariant action
  sets (pointer-style scoring). `masked_epsilon_greedy(q, mask, eps)` samples a
  valid action for exploration.

- **`replay_buffer.py`** *(experience memory)* — `PrioritizedReplayBuffer`
  stores transitions in fixed-shape numpy arrays (tokens as float16 to halve
  memory), samples proportional to TD-error priority^α with importance weights,
  and exposes `push`, `sample(batch, beta)`, `update_priorities`.

### 5.5 Top-level scripts

- **`train.py`** *(main entry point)* — the `Trainer` class: builds the
  train/eval env pools from perturbed instances, runs the Double-DQN loop
  (`run_episode`, `train_step`), evaluates periodically on the held-out split
  (`evaluate`), checkpoints (`best.pt`/`last.pt`), snapshots configs, dumps
  replay episodes, and streams events + TensorBoard scalars. Supports
  `--overfit` (single-instance sanity) and `--resume`.

- **`evaluate.py`** *(scoring)* — loads a checkpoint, runs the held-out split
  greedily or with beam search (`--beam W --branch M`), and compares against the
  `initialSolution.in` baseline via `analyze_baseline` (coverage, credit, short
  vs critical connections). Writes `evaluation.json`.

- **`demo.py`** *(live inference showcase)* — generates a **fresh, unseen**
  instance (any `--seed > 48`), loads a checkpoint, and streams every decision —
  including the top-k alternative actions and their Q-values — to a demo event
  log, throttled by `--delay` so it's watchable on the dashboard in Live mode.
  The finished episode is registered for Replay-mode scrubbing.

- **`search.py`** *(better inference)* — two search modes over greedy decoding,
  both using the value network as heuristic and batching frontier evaluations:
  `beam_search_rollout` (fixed-width frontier advanced in lockstep) and
  `astar_rollout` (A\*-style anytime best-first: priority queue on
  f = g + max-Q, seeded with a greedy-dive incumbent so it is **never worse
  than greedy**; the learned heuristic is not admissible, so no optimality
  certificate — the module docstring explains why true A\* is intractable
  here). Both record the winning action sequence; `replay_plan` re-executes it
  on a fresh env to regenerate events for the dashboard.

- **`utils.py`** *(shared plumbing)* — `load_yaml`, `set_seeds`, `pick_device`
  (CUDA else CPU), and `EventLog` (the append-only, line-buffered JSONL writer
  that decouples the trainer from the dashboard).

### 5.6 `viz/dashboard/` — live + replay dashboard

- **`server.py`** — FastAPI app. `/api/runs` lists runs; `/api/events` tails a
  run's `events.jsonl` from a byte offset (eliding bulky replay records);
  `/api/replays` returns full episode traces; `/` serves the client. Path-safe
  against directory traversal.
- **`replay.py`** — `read_events` (offset-based JSONL tailer, tolerant of
  partial trailing lines), `list_runs`, `latest_replays`.
- **`export.py`** — headless matplotlib renderer: `--gif`/`--mp4` animate a
  saved replay's network graph, or a single final PNG, using the same circular
  airport layout and connection-color scheme as the web client.
- **`static/index.html` / `app.js` / `style.css`** — the browser client
  (vanilla JS, no build step, dataviz-skill palette, light+dark). Draws the
  airport **network graph** (bases as squares, airports as dots, flown legs as
  colored edges, crew as an animated marker), the metric charts (coverage,
  reward, reward components, loss/ε), the credit-per-base gauges, and the
  Agent-decision / replay-scrubber panels. **Live** mode tails the newest run;
  **Replay** mode scrubs any dumped episode step by step with per-step reward
  breakdowns.

### 5.7 `viz/site/` + `viz/build_site.py` — the published demo

The dashboard in §5.6 reads your `runs/` directory and can start a solve as a local
subprocess, so it cannot be deployed. `viz/site/` is the public face instead: the
same rendering code over **pre-recorded JSON**, with no API calls and no model in
the browser.

- **`build_site.py`** — reads the runs named in its `SHOWS` list and writes one
  JSON per recording plus a `manifest.json` into `viz/site/data/`. Solve
  recordings keep every decision (the agent's top actions and their Q-values) and
  a sparse counter snapshot per step; training recordings keep the metric
  timelines plus the best and final episode traces. The local checkpoint path is
  dropped and floats are rounded — about 2.5 MB for four recordings.
- **`site/app.js`** — one client for both recording kinds: playback with
  scrub/step/skip, the network graph, the decision panel (solve) or the training
  charts, running counters, credit gauges and click-a-connection flight details.
- **Deploy** — `.github/workflows/pages.yml` publishes `viz/site/` to GitHub Pages
  on any push to `main` that touches it. Any static host works equally well.

### 5.8 `tests/` — see §8.

## 6. Configuration reference

Every knob, grouped by file. Times are in **minutes** unless noted.

### `config/constraints.yaml`

| Key | Meaning |
|---|---|
| `connection.min_turn_time` (30) | Minimum ground time for any connection |
| `connection.min_sit_time` (45) | Below this (but ≥ turn) = **short** connection |
| `connection.max_sit_time` (240) | Above min_sit up to here = within-duty **sit** |
| `connection.min_layover` / `max_layover` (600 / 1200) | Overnight-rest window (duty break) |
| `deadheads.enabled` (true) | Turn the deadhead action on/off |
| `deadheads.max_per_pairing` (4) | Cap on deadheads in one pairing |
| `deadheads.count_in_duty_legs` (true) | Does a deadhead occupy a duty leg slot? |
| `deadheads.credit_factor` (0.5) | Credit = flight + factor × deadhead time |
| `deadheads.reserved_action_slots` (12) | Candidate-token slots reserved for deadhead options |
| `<class>.max_duty_flying_time` | Max operated flying minutes per duty (u^c) |
| `<class>.max_legs_per_duty` | Max legs per duty (μ^c) |
| `<class>.max_duty_duration` | Max wall-clock duty span (λ) |
| `<class>.max_duties_per_pairing` | Max duties per pairing (υ) |
| `<class>.min_tafb` / `max_tafb` | Time-away-from-base window (η) |
| `base_constraints.*` | Toggle credit caps / availability / vacation enforcement |
| `robustness.critical_buffer_threshold` (15) | Static critical-connection cutoff (min slack) |
| `robustness.ncc_id_percentile` (95) | Percentile for the paper's `ID` threshold |

`<class>` is `cockpit` and `cabin` (separate blocks; cabin is looser).

### `config/reward.yaml`

| Key | Meaning |
|---|---|
| `use_delay_prediction` (false) | Master toggle: NCC (delay-aware) vs static critical term |
| `coverage.per_leg` (1.0) | Reward per covered leg |
| `coverage.terminal_uncovered` (−4.0) | Penalty × each uncovered leg at episode end |
| `cost.excess_tafb_per_hour` (−0.15) | Charge on unproductive time-away-from-base hours |
| `cost.per_pairing` (−0.5) | Fixed cost per pairing opened |
| `cost.deadhead_per_hour` (−0.4) | Charge on deadhead flying hours |
| `robustness.short_connection` (0.5) | Reward ρ for a short (same-aircraft-proxy) connection |
| `robustness.critical_connection` (−0.5) | Static critical-connection penalty (delay OFF) |
| `robustness.ncc_scale` (−0.002) | Scales `(DAT − I − ID)²` NCC penalty (delay ON) |
| `robustness.ncc_cfa_compensation` (true) | Short connection cancels an NCC penalty (paper Eq. 5) |
| `preferences.per_preferred_leg` (0.3) | Reward × preference score of a covered leg |
| `penalties.strand` (−8.0) | Penalty when an open pairing is discarded (M) |

Each of `coverage/cost/robustness/preferences` also has an `enabled` flag.

### `config/model.yaml`

`d_model` (192), `depth` (4), `n_heads` (4), `d_ff` (384), `airport_dim` (16),
`dropout` (0.0), `max_airports` (64). Drop to `d_model 128 / depth 3 / d_ff 256`
for CPU-only machines.

### `config/train.yaml`

| Key | Meaning |
|---|---|
| `device` (auto) | `auto` \| `cuda` \| `cpu` |
| `mixed_precision` (true) | AMP on CUDA |
| `crew_class` (cockpit) | Which policy to train |
| `instances` (`[instance1]`) | Base instance folder name(s) under `data_root` |
| `data_root` (`..`) | Where the `instanceN/` folders live, relative to `crew_rl/` |
| `max_actions` (64) | Token budget K (max candidate actions per step) |
| `perturb.*` | Jitter/subsample/resample ranges + `n_train` / `n_eval` split sizes |
| `episodes` (700) | Training episodes |
| `gamma` (1.0) | Discount (paper uses 1) |
| `lr` (3e-4), `batch_size` (128), `buffer_capacity` (60000) | Optimizer / replay |
| `warmup_steps` (2000) | Env steps before learning starts |
| `train_every` (4) | Env steps per gradient step |
| `target_update_every` (2500) | Env steps between hard target syncs |
| `grad_clip` (10.0) | Gradient-norm clip |
| `epsilon.{start,end,decay_steps}` (1.0, 0.05, 150000) | Linear ε schedule over env steps |
| `prioritized_replay.{alpha,beta_start,beta_end}` (0.6, 0.4, 1.0) | PER schedule |
| `eval_every_episodes` (20), `eval_episodes` (4) | Held-out eval cadence |
| `checkpoint_every_episodes` (25) | Checkpoint cadence |
| `log_dir` (runs) | Where runs are written |

## 7. Command cookbook

Run everything from the `crew_rl/` directory. Instance data is expected at
`../instanceN/instanceN` (set by `data_root`).

```bash
# Setup
pip install -r requirements.txt
pytest tests -q                      # 84 tests: schema/masking/feasibility/reward/search/smoke

# Sanity check: overfit a single instance (coverage should climb well over random)
python train.py --overfit --episodes 80 --run-name sanity

# Train a policy (defaults from config/train.yaml)
python train.py --crew-class cockpit --run-name my-cockpit
python train.py --crew-class cabin   --run-name my-cabin
python train.py --resume runs/my-cockpit          # continue (NOT while it's still running)

# Watch training live (separate terminal)
python -m viz.dashboard.server --port 8000        # then open http://127.0.0.1:8000
tensorboard --logdir runs                          # or TensorBoard

# Evaluate on the held-out split + compare to the GERAD baseline
python evaluate.py --checkpoint runs/my-cockpit/best.pt
python evaluate.py --checkpoint runs/my-cockpit/best.pt --beam 8 --branch 4   # beam search

# Live inference showcase on a brand-new (unseen) instance — watch decisions form
python demo.py --checkpoint runs/my-cockpit/best.pt --seed 101        # seed>48 = unseen
python demo.py --checkpoint runs/my-cabin/best.pt --crew-class cabin --seed 202 --delay 0.05

# Export figures for the paper (PNG always; GIF via Pillow; MP4 needs ffmpeg)
python -m viz.dashboard.export --run runs/my-cockpit --tag best --gif
```

## 8. Testing

`pytest tests -q` runs the whole suite (84 tests, ~10–20 s). What each file
guards:

| File | Guards |
|---|---|
| `test_loader.py` | Every GERAD file format parses; malformed inputs raise `SchemaError`; real instance1 loads |
| `test_generators.py` | Vacation/preference ports match the C++ semantics; perturbation is valid & deterministic |
| `test_masking.py` | Buffer windows, duty/pairing limits, deadhead legality, return-reachability |
| `test_env_invariants.py` | **Feasibility invariant**: over random rollouts, an independent re-checker confirms every finished pairing is legal (incl. the ½-credit deadhead ledger) — zero violations |
| `test_reward.py` | Each reward term fires exactly when it should, including delay ON/OFF and deadhead-cost paths; a hand-built mini-instance hits a known return |
| `test_smoke_train.py` | Q-net masks invalid actions and survives all-masked terminals; buffer round-trips; a tiny end-to-end run produces a checkpoint |
| `test_search.py` | `env.clone()` is truly independent; beam search stays feasible |
| `test_dashboard.py` | JSONL tailer handles partial lines/offsets; API elides replays and blocks path traversal |

The feasibility invariant is the load-bearing test: because all legality is in
the mask, *any* rule bug shows up as a random rollout constructing an illegal
pairing, which the independent verifier in `test_env_invariants.py` catches.

## 9. How to extend the system

- **Change a constraint threshold** → edit `config/constraints.yaml`. No code
  change; no retrain needed unless it changes the observation.
- **Re-weight or ablate the reward** → edit `config/reward.yaml` (flip an
  `enabled` flag or a weight). No retrain to *evaluate* a different reward, but
  retrain to *learn against* it.
- **Add a new reward term** → add a weight to `reward.yaml`, a branch in the
  relevant `RewardComputer.on_*` method (`env/reward.py`), and a unit test in
  `test_reward.py`.
- **Add a new observation feature** → append to `TOKEN_FEATURES` or
  `GLOBAL_FEATURES` in `env/crew_pairing_env.py`, set it in `_leg_token` /
  `_global_features`. This changes the network input dimension → **retrain**
  (old checkpoints become incompatible).
- **Add a new action type** (like deadheads were added) → extend the candidate
  enumerators (`_append_candidates`), the mutation methods (`_do_append`), the
  mask/legality in `env/masking.py`, a token feature, the reward, the dashboard
  edge style, and the feasibility verifier. Retrain.
- **Train on more instances / cross-network generalization** → set
  `instances: [instance1, instance2, ...]` in `train.yaml`.
- **Turn on delay-aware robustness (NCC)** → set `use_delay_prediction: true`
  in `reward.yaml`; the env builds a `DelayRiskModel` and computes the `ID`
  threshold automatically.
- **Swap in a real delay predictor** → replace `DelayRiskModel.dat` in
  `env/delay_risk.py` with your model; nothing else changes.
- **Bigger/smaller network** → edit `config/model.yaml`. Retrain.

## 10. Glossary

- **Leg** — one scheduled flight between two airports.
- **Duty** — a workday: a sequence of legs within duty-time limits, ended by a
  layover.
- **Pairing** — a sequence of duties separated by layovers, starting and ending
  at the same crew base.
- **Base** — an airport where crews are stationed (`status/isBase = 1`).
- **Deadhead** — a crew rides a leg as a passenger to reposition; earns ½ credit,
  covers nothing.
- **Sit / short / layover connection** — connection types by ground time:
  short `[turn, sit)`, sit `[sit, max_sit]`, layover `[min_lay, max_lay]`.
- **Critical connection** — a feasible connection whose slack buffer is too
  small to absorb disruption (static: slack < 15 min).
- **NCC (new critical connection)** — the paper's delay-aware critical
  connection: predicted delay exceeds the buffer by more than the `ID` threshold.
- **Coverage** — fraction of the month's legs that end up operated by some
  pairing.
- **Stranding** — an open pairing with no legal continuation and no way home; it
  is discarded, its operated legs become uncoverable, and a penalty fires.
- **TAFB** — Time Away From Base (η), the pairing's total span.
- **Credit** — the pay measure: operated flight time + ½ × deadhead time.
- **Horizon minutes** — the single time axis: minutes since 2000-01-01 00:00.

## 11. Companion docs

- [`paper_notes.md`](paper_notes.md) — verbatim extraction of the source
  paper's equations and rules, each confidence-tagged.
- [`mdp_design.md`](mdp_design.md) — why sequential pairing construction, the
  exact token schema, action semantics, the stranding guard, deadhead actions.
- [`assumptions.md`](assumptions.md) — every modelling assumption with a
  confidence tag (data quirks `A-D*`, feasibility `A-F*`, reward `A-R*`, MDP
  `A-M*`).
- [`results.md`](results.md) — measured results: training curves, held-out
  coverage, baseline comparison, the coverage diagnosis, and beam-search gains.
