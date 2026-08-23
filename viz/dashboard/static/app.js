/* crew_rl live dashboard client — vanilla JS, no dependencies.
   Live mode: polls /api/events (JSONL tail) and redraws charts + the latest
   replay trace. Replay mode: scrub any dumped episode step by step. */
"use strict";

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = {
  run: null, offset: 0, episodes: [], evals: [], replays: [],
  mode: "live", replayIdx: -1, cursor: 0, playing: false, timer: null,
  polling: null, lastEventT: 0, demo: null, pollCount: 0,
  hitEdges: [],            // screen-space samples for edge click hit-testing
  selected: null,          // {leg, pairing} of the clicked edge
  pendingSolveRun: null,   // run name we're waiting to appear after /api/solve
};

const CONN = { 1: "short", 2: "sit", 3: "layover" };
const connColor = (c) => ({ sit: css("--s1"), short: css("--s2"), layover: css("--s5"),
                            critical: css("--st-serious"), ncc: css("--st-critical"),
                            start: css("--s1"), deadhead: css("--muted") })[c] || css("--muted");

/* ---------------------------------------------------------------- charts */

function sizeCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const r = cv.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  cv.width = r.width * dpr; cv.height = r.height * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

// series: [{pts:[[x,y],...], color, dash?}], hover shows nearest x values
const chartHover = {};
function lineChart(cvId, series, opts = {}) {
  const cv = $(cvId), s = sizeCanvas(cv);
  if (!s) return;
  const { ctx, w, h } = s;
  const padL = 34, padR = 6, padT = 6, padB = 16;
  ctx.clearRect(0, 0, w, h);
  const all = series.flatMap(sr => sr.pts);
  if (!all.length) { ctx.fillStyle = css("--muted"); ctx.fillText("waiting for data…", padL, h / 2); return; }
  let xmin = Math.min(...all.map(p => p[0])), xmax = Math.max(...all.map(p => p[0]));
  let ymin = opts.ymin ?? Math.min(...all.map(p => p[1])), ymax = opts.ymax ?? Math.max(...all.map(p => p[1]));
  if (xmax === xmin) xmax = xmin + 1;
  if (ymax === ymin) { ymax += 1; ymin -= 1; }
  const X = (x) => padL + (x - xmin) / (xmax - xmin) * (w - padL - padR);
  const Y = (y) => padT + (1 - (y - ymin) / (ymax - ymin)) * (h - padT - padB);

  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
  ctx.fillStyle = css("--muted"); ctx.font = "10px system-ui";
  for (let i = 0; i <= 3; i++) {
    const yv = ymin + (ymax - ymin) * i / 3, y = Y(yv);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(Math.abs(yv) >= 100 ? yv.toFixed(0) : yv.toFixed(2), 2, y + 3);
  }
  for (const sr of series) {
    ctx.strokeStyle = sr.color; ctx.lineWidth = 2;
    ctx.setLineDash(sr.dash ? [4, 3] : []);
    ctx.beginPath();
    sr.pts.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
    ctx.stroke(); ctx.setLineDash([]);
    if (sr.pts.length === 1) {
      ctx.fillStyle = sr.color;
      ctx.beginPath(); ctx.arc(X(sr.pts[0][0]), Y(sr.pts[0][1]), 3, 0, 7); ctx.fill();
    }
  }
  const hv = chartHover[cvId];
  if (hv != null) {
    const xv = xmin + (hv - padL) / (w - padL - padR) * (xmax - xmin);
    ctx.strokeStyle = css("--axis"); ctx.beginPath(); ctx.moveTo(hv, padT); ctx.lineTo(hv, h - padB); ctx.stroke();
    const rows = series.map(sr => {
      let best = null;
      for (const p of sr.pts) if (!best || Math.abs(p[0] - xv) < Math.abs(best[0] - xv)) best = p;
      return best ? `${best[1].toFixed(2)} @ep${best[0]}` : "—";
    });
    showTooltip(cv, hv, rows.join("  ·  "));
  }
  cv.onmousemove = (e) => { chartHover[cvId] = e.offsetX; redrawCharts(); };
  cv.onmouseleave = () => { chartHover[cvId] = null; hideTooltip(); redrawCharts(); };
}

function showTooltip(anchor, x, text) {
  const t = $("tooltip"), r = anchor.getBoundingClientRect();
  t.textContent = text; t.style.display = "block";
  t.style.left = Math.min(r.left + x + 10, window.innerWidth - 240) + "px";
  t.style.top = (r.top - 4) + "px";
}
function hideTooltip() { $("tooltip").style.display = "none"; }

function redrawCharts() {
  const eps = state.episodes, evs = state.evals;
  lineChart("ch-coverage", [
    { pts: eps.map(e => [e.episode, e.coverage]), color: css("--s1") },
    { pts: evs.map(e => [e.episode, e.coverage]), color: css("--s2") },
  ], { ymin: 0, ymax: 1 });
  lineChart("ch-reward", [
    { pts: eps.map(e => [e.episode, e.reward_total]), color: css("--s1") },
    { pts: evs.map(e => [e.episode, e.reward]), color: css("--s2") },
  ]);
  lineChart("ch-terms", [
    { pts: eps.map(e => [e.episode, e.reward_terms?.coverage ?? 0]), color: css("--s1") },
    { pts: eps.map(e => [e.episode, e.reward_terms?.cost ?? 0]), color: css("--s3") },
    { pts: eps.map(e => [e.episode, e.reward_terms?.robustness ?? 0]), color: css("--s2") },
    { pts: eps.map(e => [e.episode, e.reward_terms?.preference ?? 0]), color: css("--s5") },
    { pts: eps.map(e => [e.episode, e.reward_terms?.penalty ?? 0]), color: css("--s6") },
  ]);
  const losses = eps.filter(e => e.loss != null);
  lineChart("ch-loss", [
    { pts: losses.map(e => [e.episode, e.loss]), color: css("--s1") },
    { pts: eps.map(e => [e.episode, e.eps]), color: css("--s3"), dash: true },
  ]);
}

/* ------------------------------------------------------------- side panels */

function updateCounters(ep) {
  if (!ep) return;
  $("c-cov").textContent = (ep.coverage * 100).toFixed(1) + "%";
  $("c-pair").textContent = ep.pairings;
  $("c-short").textContent = ep.short_connections;
  $("c-crit").textContent = ep.critical_connections;
  $("c-ncc").textContent = ep.nccs;
  $("c-strand").textContent = ep.stranded;
  $("c-dh").textContent = ep.deadheads ?? 0;
  const g = $("gauges"); g.innerHTML = "";
  if (ep.credit_used) {
    for (const [base, used] of Object.entries(ep.credit_used)) {
      const cap = ep.credit_cap?.[base];
      const frac = cap ? used / cap : 0;
      g.insertAdjacentHTML("beforeend", `
        <div class="gauge">
          <div class="l"><span>${base}</span><span>${used.toFixed(0)}${cap ? " / " + cap.toFixed(0) + " h" : " h"}</span></div>
          <div class="bar"><div class="fill${frac > 1 ? " over" : ""}" style="width:${Math.min(100, frac * 100)}%"></div></div>
        </div>`);
    }
  }
}

/* ------------------------------------------------------------ graph panel */

function layoutAirports(replay) {
  const bases = new Set(replay.bases);
  const outs = replay.airports.filter(a => !bases.has(a));
  const pos = {};
  const R = 1.0, r0 = 0.35;
  outs.forEach((a, i) => {
    const th = 2 * Math.PI * i / outs.length - Math.PI / 2;
    pos[a] = [R * Math.cos(th), R * Math.sin(th)];
  });
  replay.bases.forEach((b, i) => {
    const th = 2 * Math.PI * i / replay.bases.length - Math.PI / 2;
    pos[b] = [r0 * Math.cos(th), r0 * Math.sin(th)];
  });
  return pos;
}

/* Build per-event edge list up to cursor. Edge = flown leg colored by the
   connection type that led into it; strand recolors the pairing. */
function edgesUpTo(replay, cursor) {
  const edges = []; const byPairing = {};
  let crewAt = null, lastEv = null;
  for (let i = 0; i < cursor; i++) {
    const ev = replay.events[i]; lastEv = ev;
    if (ev.type === "start" || ev.type === "append") {
      const leg = replay.legs[ev.leg]; if (!leg) continue;
      let kind = ev.type === "start" ? "start" : CONN[ev.conn] || "sit";
      if (ev.dh) kind = "deadhead";
      else if (ev.type === "append" && (ev.reward?.robustness ?? 0) < 0)
        kind = state.useDelay ? "ncc" : "critical";
      const e = { from: leg.dep, to: leg.arr, kind, pairing: ev.pairing, leg: ev.leg };
      edges.push(e); (byPairing[ev.pairing] ??= []).push(e);
      crewAt = leg.arr;
    } else if (ev.type === "strand") {
      (byPairing[ev.pairing] || []).forEach(e => { e.kind = "strand"; });
      crewAt = null;
    } else if (ev.type === "close") {
      crewAt = null;
    }
  }
  return { edges, crewAt, lastEv };
}

function drawGraph() {
  const cv = $("graph"), s = sizeCanvas(cv);
  if (!s) return;
  const { ctx, w, h } = s;
  ctx.clearRect(0, 0, w, h);
  // live mode prefers the in-flight demo stream if one is active
  const replay = (state.mode === "live" && state.demo) ? state.demo
                 : state.replays[state.replayIdx];
  if (!replay) {
    ctx.fillStyle = css("--muted");
    ctx.fillText("no episode trace yet — replays are dumped at eval time", 20, 30);
    return;
  }
  const pos = layoutAirports(replay);
  const cx = w / 2, cy = h / 2, sc = Math.min(w, h) * 0.42;
  const P = (a) => [cx + pos[a][0] * sc, cy + pos[a][1] * sc];
  const cursor = state.mode === "replay" ? state.cursor : replay.events.length;
  const { edges, crewAt, lastEv } = edgesUpTo(replay, cursor);

  // edges (curved quadratics; latest pairing thicker; selected edge ringed)
  const lastPairing = lastEv?.pairing;
  state.hitEdges = [];
  for (const e of edges) {
    const [x1, y1] = P(e.from), [x2, y2] = P(e.to);
    const mx = (x1 + x2) / 2 + (y2 - y1) * 0.12, my = (y1 + y2) / 2 - (x2 - x1) * 0.12;
    const isSel = state.selected && state.selected.leg === e.leg &&
                  state.selected.pairing === e.pairing;
    if (isSel) {   // halo under the selected edge
      ctx.strokeStyle = css("--s3"); ctx.globalAlpha = 0.9; ctx.lineWidth = 5;
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.quadraticCurveTo(mx, my, x2, y2); ctx.stroke();
    }
    ctx.strokeStyle = e.kind === "strand" ? css("--st-critical") : connColor(e.kind);
    ctx.globalAlpha = isSel ? 1 : (e.pairing === lastPairing ? 0.95 : 0.35);
    ctx.lineWidth = isSel ? 2.8 : (e.pairing === lastPairing ? 2.4 : 1.4);
    ctx.setLineDash(e.kind === "layover" ? [5, 4] :
                    e.kind === "deadhead" ? [2, 3] : []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.quadraticCurveTo(mx, my, x2, y2); ctx.stroke();
    // sample the curve for click hit-testing
    const pts = [];
    for (let t = 0; t <= 1.001; t += 0.1) {
      const u = 1 - t;
      pts.push([u * u * x1 + 2 * u * t * mx + t * t * x2,
                u * u * y1 + 2 * u * t * my + t * t * y2]);
    }
    state.hitEdges.push({ pts, e });
  }
  ctx.globalAlpha = 1; ctx.setLineDash([]);

  // nodes
  ctx.font = "10px system-ui"; ctx.textAlign = "center";
  for (const a of replay.airports) {
    const [x, y] = P(a);
    if (replay.bases.includes(a)) {
      ctx.fillStyle = css("--s1");
      ctx.fillRect(x - 6, y - 6, 12, 12);
      ctx.strokeStyle = css("--surface-1"); ctx.lineWidth = 2; ctx.strokeRect(x - 6, y - 6, 12, 12);
      ctx.fillStyle = css("--ink"); ctx.fillText(a, x, y - 10);
    } else {
      ctx.fillStyle = css("--muted");
      ctx.beginPath(); ctx.arc(x, y, 3.5, 0, 7); ctx.fill();
      ctx.fillStyle = css("--muted"); ctx.fillText(a, x, y - 7);
    }
  }
  // crew position
  if (crewAt && pos[crewAt]) {
    const [x, y] = P(crewAt);
    ctx.fillStyle = css("--s3");
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
    ctx.strokeStyle = css("--surface-1"); ctx.lineWidth = 2; ctx.stroke();
  }
  const sm = replay.summary || {};
  const cov = replay === state.demo && state.demo.liveCoverage != null
    ? state.demo.liveCoverage : (sm.coverage || 0);
  $("graph-title").textContent =
    `Episode network — ${replay.tag || ""} ep${replay.episode} · ${sm.instance || ""} · ` +
    `${sm.crew_class || ""} · coverage ${(100 * cov).toFixed(1)}%`;
}

/* ------------------------------------------------------ flight inspection */

function activeReplay() {
  return (state.mode === "live" && state.demo) ? state.demo
         : state.replays[state.replayIdx];
}

function fmtT(mins) {
  const d = Math.floor(mins / 1440) + 1;
  const h = String(Math.floor((mins % 1440) / 60)).padStart(2, "0");
  const m = String(mins % 60).padStart(2, "0");
  return `Jan ${d}, ${h}:${m}`;
}

function graphClick(ev) {
  const rect = $("graph").getBoundingClientRect();
  const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  let best = null, bestD = 121; // 11px threshold, squared
  for (const { pts, e } of state.hitEdges) {
    for (const [px, py] of pts) {
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < bestD) { bestD = d; best = e; }
    }
  }
  state.selected = best ? { leg: best.leg, pairing: best.pairing } : null;
  if (best) showFlightDetails(best);
  else $("flight-panel").style.display = "none";
  drawGraph();
}

function showFlightDetails(edge) {
  const replay = activeReplay();
  if (!replay) return;
  const leg = replay.legs[edge.leg];
  const cutoff = state.mode === "replay" ? state.cursor : replay.events.length;
  // every appearance of this leg in the episode so far: operator + dh riders
  let operator = null;
  const riders = [];
  for (const ev of replay.events.slice(0, cutoff)) {
    if (ev.leg !== edge.leg || (ev.type !== "start" && ev.type !== "append")) continue;
    if (ev.dh) riders.push(ev);
    else operator = ev;
  }
  const sm = replay.summary || {};
  const durM = leg.arr_t - leg.dep_t;
  const dur = `${Math.floor(durM / 60)}h${String(durM % 60).padStart(2, "0")}`;
  const crewOf = (ev) =>
    `Pairing #${ev.pairing}${ev.base ? ` · base ${ev.base}` : ""}` +
    `${sm.crew_class ? ` · ${sm.crew_class} crew` : ""}`;
  const rows = [
    `<div><b>${edge.leg}</b> &nbsp; ${leg.dep} → ${leg.arr}</div>`,
    `<div>departs ${fmtT(leg.dep_t)} · arrives ${fmtT(leg.arr_t)} · block ${dur}</div>`,
    operator
      ? `<div>✓ operated by <b>${crewOf(operator)}</b>` +
        (operator.type === "append"
          ? ` — joined via a <b>${CONN[operator.conn] || "sit"}</b> connection` +
            (operator.buffer != null ? ` (${operator.buffer} min ground time)` : "")
          : " — first leg of the pairing") + `</div>`
      : `<div>⚠ not operated by any crew${cutoff < replay.events.length ? " yet" : " in this episode (uncovered)"}</div>`,
    riders.length
      ? `<div>deadhead riders: ${riders.map(crewOf).join(" · ")}</div>` : "",
    operator?.reward
      ? `<div class="rterms">step reward: ` +
        Object.entries(operator.reward).filter(([k, v]) => k !== "total" && v !== 0)
          .map(([k, v]) => `${k} ${(+v).toFixed(2)}`).join(" · ") +
        ` · <b>total ${(operator.reward.total ?? 0).toFixed(2)}</b></div>` : "",
  ];
  $("flight-body").innerHTML = rows.filter(Boolean).join("");
  $("flight-panel").style.display = "";
}

/* ------------------------------------------------------------ solve button */

async function requestSolve() {
  const algo = $("solve-algo").value;
  const cls = activeReplay()?.summary?.crew_class || "cockpit";
  $("btn-solve").disabled = true;
  $("btn-solve").textContent = "⏳ solving…";
  try {
    const res = await fetch(`/api/solve?crew_class=${cls}&algo=${algo}`, { method: "POST" });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const data = await res.json();
    state.pendingSolveRun = data.run;
    // wait for the new run's event log to appear, then switch to it
    const t0 = Date.now();
    const poll = setInterval(async () => {
      const runs = await (await fetch("/api/runs")).json();
      if (runs.some(r => r.name === data.run)) {
        clearInterval(poll);
        const sel = $("run-select");
        sel.innerHTML = runs.map(r => `<option>${r.name}</option>`).join("");
        sel.value = data.run;
        setMode("live");
        await switchRun(data.run);
        $("btn-solve").disabled = false;
        $("btn-solve").textContent = "✈ New instance + solve";
      } else if (Date.now() - t0 > 60000) {
        clearInterval(poll);
        $("btn-solve").disabled = false;
        $("btn-solve").textContent = "✈ New instance + solve";
        $("live-label").textContent = "solve did not start — check server log";
      }
    }, 1000);
  } catch (err) {
    $("btn-solve").disabled = false;
    $("btn-solve").textContent = "✈ New instance + solve";
    $("live-label").textContent = `solve failed: ${err.message}`;
  }
}

/* --------------------------------------------------------- demo decisions */

function updateDecision(rec) {
  $("decision-panel").style.display = "";
  const ev = rec.event || {};
  const alts = rec.considered || [];
  const qs = alts.map(a => a.q);
  const qmin = Math.min(...qs), qmax = Math.max(...qs);
  const W = (q) => qmax === qmin ? 60 : 8 + 72 * (q - qmin) / (qmax - qmin);
  $("decision-body").innerHTML =
    `<div>step ${rec.step} · <b>${ev.type}</b> ${ev.leg || ""}` +
    (ev.type === "append" ? ` · ${CONN[ev.conn] || ""}` : "") +
    ` · coverage ${(100 * rec.coverage).toFixed(1)}%</div>` +
    alts.map(a => `<div class="alt${a.chosen ? " chosen" : ""}">` +
      `<span class="bar-q" style="width:${W(a.q)}px"></span>` +
      `<span class="q">Q=${a.q.toFixed(2)}</span>` +
      `<span>${a.action} ${a.leg || ""} ${a.route || ""}${a.conn ? " · " + a.conn : ""}` +
      `${a.chosen ? " ✓" : ""}</span></div>`).join("");
}

/* -------------------------------------------------------------- replay UI */

function setCursor(i) {
  const replay = state.replays[state.replayIdx];
  if (!replay) return;
  state.cursor = Math.max(0, Math.min(i, replay.events.length));
  $("scrub").max = replay.events.length;
  $("scrub").value = state.cursor;
  $("step-label").textContent = `${state.cursor} / ${replay.events.length}`;
  const ev = replay.events[state.cursor - 1];
  if (ev) {
    const r = ev.reward || {};
    const conn = ev.type === "append" ? ` · ${CONN[ev.conn] || ""}` : "";
    $("step-info").innerHTML =
      `<b>${ev.type}</b> ${ev.leg || ""}${conn} · pairing ${ev.pairing}` +
      ` <span class="rterms">` +
      Object.entries(r).filter(([k]) => k !== "total")
        .map(([k, v]) => `${k}: ${(+v).toFixed(2)}`).join(" · ") +
      ` · <b>total ${(r.total ?? 0).toFixed(2)}</b></span>`;
  } else $("step-info").textContent = "—";
  drawGraph();
}

function play(on) {
  state.playing = on;
  $("btn-play").textContent = on ? "⏸" : "▶";
  clearInterval(state.timer);
  if (on) state.timer = setInterval(() => {
    const replay = state.replays[state.replayIdx];
    if (!replay || state.cursor >= replay.events.length) return play(false);
    setCursor(state.cursor + 1);
  }, +$("speed").value);
}

function refreshReplaySelect() {
  const sel = $("replay-select");
  sel.innerHTML = state.replays.map((r, i) =>
    `<option value="${i}">${r.tag || "replay"} · ep${r.episode} · cov ${(100 * (r.summary?.coverage || 0)).toFixed(0)}%</option>`).join("");
  if (state.replayIdx >= 0) sel.value = state.replayIdx;
}

/* ----------------------------------------------------------------- polling */

async function pollOnce() {
  if (!state.run) return;
  try {
    const res = await fetch(`/api/events?run=${encodeURIComponent(state.run)}&offset=${state.offset}`);
    const data = await res.json();
    state.offset = data.offset;
    let newEp = null, demoTouched = false;
    for (const rec of data.records) {
      if (rec.kind === "episode") { state.episodes.push(rec); newEp = rec; }
      else if (rec.kind === "eval") state.evals.push(rec);
      else if (rec.kind === "done") $("live-label").textContent = "run finished";
      else if (rec.kind === "demo_start") {
        state.demo = { legs: rec.legs, bases: rec.bases, airports: rec.airports,
                       events: [], tag: "live demo", episode: rec.seed,
                       liveCoverage: 0,
                       summary: { instance: rec.instance, crew_class: rec.crew_class } };
        // reset the "Latest Episode" panel so stale training values don't linger
        updateCounters({ coverage: 0, pairings: 0, short_connections: 0,
                         critical_connections: 0, nccs: 0, stranded: 0,
                         deadheads: 0, credit_used: {}, credit_cap: {} });
        demoTouched = true;
      } else if (rec.kind === "demo_step" && state.demo) {
        state.demo.events.push(rec.event);
        state.demo.liveCoverage = rec.coverage;
        if (rec.considered) updateDecision(rec);
        if (rec.stats) updateCounters(rec.stats);   // live "Latest Episode" values
        demoTouched = true;
      } else if (rec.kind === "demo_end" && state.demo) {
        state.demo.summary = rec.summary;
        state.demo.liveCoverage = null;
        $("live-label").textContent = "demo finished";
        updateCounters(rec.summary);
        demoTouched = true;
      }
      state.lastEventT = rec.t || state.lastEventT;
    }
    if (demoTouched && state.mode === "live") drawGraph();
    if (data.new_replays > 0) {
      const rr = await fetch(`/api/replays?run=${encodeURIComponent(state.run)}`);
      state.replays = await rr.json();
      state.useDelay = state.replays.some(r => (r.summary?.nccs || 0) > 0);
      refreshReplaySelect();
      if (state.mode === "live") state.replayIdx = state.replays.length - 1;
      if (state.replayIdx < 0 && state.replays.length) state.replayIdx = state.replays.length - 1;
    }
    if (newEp) { updateCounters(newEp); redrawCharts(); }
    if (data.records.length || data.new_replays) drawGraph();
    const fresh = (Date.now() / 1000 - state.lastEventT) < 30;
    $("live-dot").className = fresh ? "on" : "";
    const lbl = $("live-label").textContent;
    if (lbl !== "run finished" && lbl !== "demo finished")
      $("live-label").textContent = fresh
        ? (state.demo ? "demo live" : "training live") : "idle";
    // pick up runs created after page load (e.g. a new demo)
    if (++state.pollCount % 7 === 0) {
      const runs = await (await fetch("/api/runs")).json();
      const sel = $("run-select");
      if (runs.length !== sel.options.length) {
        const cur = sel.value;
        sel.innerHTML = runs.map(r => `<option>${r.name}</option>`).join("");
        sel.value = cur;
      }
    }
  } catch (e) { $("live-label").textContent = "server unreachable"; }
}

async function switchRun(run) {
  state.run = run; state.offset = 0;
  state.episodes = []; state.evals = []; state.replays = [];
  state.replayIdx = -1; state.cursor = 0; state.demo = null;
  state.selected = null;
  $("flight-panel").style.display = "none";
  $("decision-panel").style.display = "none";
  $("live-label").textContent = "idle";
  $("run-meta").textContent = run;
  await pollOnce();
  redrawCharts(); drawGraph();
  if (state.replays.length) setCursor(state.replays.at(-1).events.length);
}

async function init() {
  const runs = await (await fetch("/api/runs")).json();
  const sel = $("run-select");
  sel.innerHTML = runs.map(r => `<option>${r.name}</option>`).join("");
  sel.onchange = () => switchRun(sel.value);
  $("mode-live").onclick = () => setMode("live");
  $("mode-replay").onclick = () => setMode("replay");
  $("graph").addEventListener("click", graphClick);
  $("btn-solve").onclick = requestSolve;
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.selected) {
      state.selected = null;
      $("flight-panel").style.display = "none";
      drawGraph();
    }
  });
  $("replay-select").onchange = (e) => { state.replayIdx = +e.target.value; setCursor(0); };
  $("scrub").oninput = (e) => setCursor(+e.target.value);
  $("btn-play").onclick = () => play(!state.playing);
  window.addEventListener("resize", () => { redrawCharts(); drawGraph(); });
  if (runs.length) {
    sel.value = runs.reduce((a, b) => a.mtime > b.mtime ? a : b).name;
    await switchRun(sel.value);
  }
  state.polling = setInterval(pollOnce, 1500);
}

function setMode(m) {
  state.mode = m;
  $("mode-live").classList.toggle("active", m === "live");
  $("mode-replay").classList.toggle("active", m === "replay");
  $("replay-select").style.display = m === "replay" ? "" : "none";
  $("replay-bar").classList.toggle("visible", m === "replay");
  if (m === "replay" && state.replayIdx < 0 && state.replays.length)
    state.replayIdx = state.replays.length - 1;
  if (m === "replay") setCursor(0); else { play(false); drawGraph(); }
}

init();
