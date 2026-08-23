# Prompt for a slide-generating AI

> Paste the text below into your slide generator (Gamma, Beautiful.ai, Tome,
> Copilot/Designer, Claude, etc.). Attach or paste `docs/presentation_context.md`
> alongside it as the source material.

---

You are an expert presentation designer and technical storyteller. Create a
polished, conference-quality slide deck (~14–15 slides) explaining a research
project: **Deep Reinforcement Learning for Airline Crew Pairing**. Use the
attached context document as the single source of truth for all facts, numbers,
and structure — do not invent metrics, and preserve every figure exactly as
written (e.g. held-out coverage 0.629 cockpit / 0.658 cabin; robustness 53 vs 10
short and 85 vs 310 critical connections; ~935 env steps per episode).

**Audience:** technical but mixed — operations-research/ML researchers plus
airline-operations stakeholders. Assume familiarity with optimization but not with
deep RL specifics. Explain the transformer-DQN and the MDP in plain, intuitive
terms with one concrete analogy each.

**Narrative arc:** problem & business stakes → why classical column generation is
expensive/instance-specific → our contribution (a policy that generalizes, is
feasible by construction, and optimizes robustness) → the MDP (START/APPEND/CLOSE,
feasibility lives in the action mask) → the ViT-style Double/Dueling DQN → training
across perturbed instances with a disjoint held-out split → results (coverage, then
the robustness win) → inference-time beam/A\* search → the live dashboard demo →
honest diagnosis of the coverage gap and the deadhead-extension roadmap.

**Slide requirements:**
- Follow the suggested slide outline in the context doc (§8), one idea per slide.
- Each slide: a short punchy title, 3–5 tight bullet points (not paragraphs), and a
  suggested visual (diagram, chart, or icon) described in a speaker-note or caption.
- Turn the two results tables into clean bar-chart comparisons (coverage vs
  baselines; robustness: short & critical connections, ours vs GERAD baseline).
- Include a schematic of the MDP loop (base → leg → leg → back to base) and a
  schematic of the token-set → transformer → per-action Q-values pipeline.
- Add concise speaker notes under each slide (2–3 sentences) that a presenter can
  read aloud.
- Keep the honest caveats in (A\* heuristic is not admissible; coverage isn't 100%
  and here's exactly why) — they demonstrate rigor.
- Mark the deadhead extension clearly as *in progress*, not a final result.
- End with a roadmap/next-steps slide and an optional backup/appendix slide
  (episode scale, 84 tests, reproducibility).

**Design & theme:** Use an **American Airlines visual theme** — American Airlines'
brand palette (navy/dark blue, silver/light gray, with red accents), a clean modern
aerospace/aviation aesthetic, and subtle flight-motif iconography (routes, wings,
airport nodes). Keep it professional, high-contrast, and readable; use the red
sparingly for emphasis and key numbers.

Output the deck slide-by-slide with titles, bullets, suggested visuals, and speaker
notes.
