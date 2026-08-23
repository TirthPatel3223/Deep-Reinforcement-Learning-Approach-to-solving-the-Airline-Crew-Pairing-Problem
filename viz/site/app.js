/* Deep RL crew pairing — static demo client. Vanilla JS, no dependencies and
   no backend: every recording is a JSON file under data/, produced offline by
   `python -m viz.build_site`. Rendering (network graph, charts, flight panel)
   is shared with the local training dashboard in viz/dashboard/static/. */
"use strict";

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = {
  shows: [],          // manifest entries
  data: null,         // the loaded recording
  kind: "solve",      // "solve" | "training"
  trace: null,        // {legs, bases, airports, events, summary, steps?}
  traceIdx: 0,        // which episode trace (training recordings ship a couple)
  cursor: 0, playing: false, timer: null,
  hitEdges: [],       // screen-space samples for edge click hit-testing
  selected: null,     // {leg, pairing} of the clicked edge
  useDelay: false,    // NCC colouring when the recording used delay prediction
};

const CONN = { 1: "short", 2: "sit", 3: "layover" };
const connColor = (c) => ({ sit: css("--s1"), short: css("--s2"), layover: css("--s5"),
                            critical: css("--st-serious"), ncc: css("--st-critical"),
                            start: css("--s1"), deadhead: css("--muted") })[c] || css("--muted");
const ALGO = { beam: "beam search", astar: "best-first search", greedy: "greedy" };
const FLIGHT_HINT = "Click any connection in the network to see the flight, the " +
  "pairing that operates it, how it joined, and the reward it earned.";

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

const chartHover = {};
function lineChart(cvId, series, opts = {}) {
  const cv = $(cvId), s = sizeCanvas(cv);
  if (!s) return;
  const { ctx, w, h } = s;
  const padL = 34, padR = 6, padT = 6, padB = 16;
  ctx.clearRect(0, 0, w, h);
  const all = series.flatMap(sr => sr.pts);
  if (!all.length) { ctx.fillStyle = css("--muted"); ctx.fillText("no data", padL, h / 2); return; }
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
  if (state.kind !== "training" || !state.data) return;
  const eps = state.data.episodes || [], evs = state.data.evals || [];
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

/* ------------------------------------------------------------ side panels */

function updateCounters(ep) {
  const dash = "—";
  $("c-cov").textContent = ep?.coverage != null ? (ep.coverage * 100).toFixed(1) + "%" : dash;
  $("c-pair").textContent = ep?.pairings ?? dash;
  $("c-short").textContent = ep?.short_connections ?? dash;
  $("c-crit").textContent = ep?.critical_connections ?? dash;
  $("c-ncc").textContent = ep?.nccs ?? dash;
  $("c-strand").textContent = ep?.stranded ?? dash;
  $("c-dh").textContent = ep?.deadheads ?? 0;
  const g = $("gauges"); g.innerHTML = "";
  const caps = state.data?.credit_cap || ep?.credit_cap || {};
  const used = ep?.credit_used || {};
  const bases = Object.keys(caps).length ? Object.keys(caps) : Object.keys(used);
  for (const base of bases) {
    const cap = caps[base], u = used[base] ?? 0;
    const frac = cap ? u / cap : 0;
    g.insertAdjacentHTML("beforeend", `
      <div class="gauge">
        <div class="l"><span>${base}</span><span>${u.toFixed(0)}${cap ? " / " + cap.toFixed(0) + " h" : " h"}</span></div>
        <div class="bar"><div class="fill${frac > 1 ? " over" : ""}" style="width:${Math.min(100, frac * 100)}%"></div></div>
      </div>`);
  }
}

/** Counters at `cursor`. Snapshots are sparse (one env step can emit several
    events), so walk back to the most recent one. */
function statsAt(cursor) {
  const t = state.trace;
  if (!t) return null;
  if (state.kind === "training") return t.summary;
  if (cursor <= 0) return { coverage: 0, pairings: 0, short_connections: 0,
                            critical_connections: 0, nccs: 0, stranded: 0,
                            deadheads: 0, credit_used: {} };
  if (cursor >= t.steps.length) return state.data.summary;
  for (let i = cursor - 1; i >= 0; i--) if (t.steps[i].stats) return t.steps[i].stats;
  return null;
}

function decisionAt(cursor) {
  const t = state.trace;
  if (state.kind !== "solve" || !t || cursor <= 0) return null;
  for (let i = Math.min(cursor, t.steps.length) - 1; i >= 0; i--) {
    const s = t.steps[i];
    if (s.considered) return s;
  }
  return null;
}

function updateDecision(rec) {
  if (!rec) { $("decision-body").innerHTML = '<span class="meta">press play to watch the agent choose</span>'; return; }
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
      `${a.chosen ? " (chosen)" : ""}</span></div>`).join("");
}

/* ------------------------------------------------------------ graph panel */

function layoutAirports(trace) {
  const bases = new Set(trace.bases);
  const outs = trace.airports.filter(a => !bases.has(a));
  const pos = {};
  const R = 1.0, r0 = 0.35;
  outs.forEach((a, i) => {
    const th = 2 * Math.PI * i / outs.length - Math.PI / 2;
    pos[a] = [R * Math.cos(th), R * Math.sin(th)];
  });
  trace.bases.forEach((b, i) => {
    const th = 2 * Math.PI * i / trace.bases.length - Math.PI / 2;
    pos[b] = [r0 * Math.cos(th), r0 * Math.sin(th)];
  });
  return pos;
}

/* Edge list up to the cursor. An edge is a flown leg, coloured by the
   connection that led into it; a strand recolours its whole pairing. */
function edgesUpTo(trace, cursor) {
  const edges = []; const byPairing = {};
  let crewAt = null, lastEv = null;
  for (let i = 0; i < cursor; i++) {
    const ev = trace.events[i]; lastEv = ev;
    if (ev.type === "start" || ev.type === "append") {
      const leg = trace.legs[ev.leg]; if (!leg) continue;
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
  const trace = state.trace;
  if (!trace) {
    ctx.fillStyle = css("--muted");
    ctx.fillText("loading…", 20, 30);
    return;
  }
  const pos = layoutAirports(trace);
  const cx = w / 2, cy = h / 2, sc = Math.min(w, h) * 0.42;
  const P = (a) => [cx + pos[a][0] * sc, cy + pos[a][1] * sc];
  const { edges, crewAt, lastEv } = edgesUpTo(trace, state.cursor);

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
    const pts = [];
    for (let t = 0; t <= 1.001; t += 0.1) {
      const u = 1 - t;
      pts.push([u * u * x1 + 2 * u * t * mx + t * t * x2,
                u * u * y1 + 2 * u * t * my + t * t * y2]);
    }
    state.hitEdges.push({ pts, e });
  }
  ctx.globalAlpha = 1; ctx.setLineDash([]);

  ctx.font = "10px system-ui"; ctx.textAlign = "center";
  for (const a of trace.airports) {
    const [x, y] = P(a);
    if (trace.bases.includes(a)) {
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
  if (crewAt && pos[crewAt]) {
    const [x, y] = P(crewAt);
    ctx.fillStyle = css("--s3");
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
    ctx.strokeStyle = css("--surface-1"); ctx.lineWidth = 2; ctx.stroke();
  }

  const d = state.data, sm = trace.summary || {};
  const cov = state.kind === "solve"
    ? (state.cursor > 0 ? (statsAt(state.cursor)?.coverage ?? 0) : 0)
    : (sm.coverage || 0);
  const who = `${d.crew_class || ""} crew`;
  const what = state.kind === "solve"
    ? `${ALGO[d.algo] || d.algo} · ${d.instance}`
    : `${trace.label || "episode"} ${trace.episode ?? ""} · ${sm.instance || ""}`;
  $("graph-title").textContent = `${who} · ${what} · coverage ${(100 * cov).toFixed(1)}%`;
}

/* ------------------------------------------------------ flight inspection */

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
  if (best) showFlightDetails(best); else clearFlightDetails();
  drawGraph();
}

function showFlightDetails(edge) {
  const trace = state.trace;
  if (!trace) return;
  const leg = trace.legs[edge.leg];
  const cutoff = state.cursor;
  let operator = null;
  const riders = [];
  for (const ev of trace.events.slice(0, cutoff)) {
    if (ev.leg !== edge.leg || (ev.type !== "start" && ev.type !== "append")) continue;
    if (ev.dh) riders.push(ev);
    else operator = ev;
  }
  const cls = state.data.crew_class;
  const durM = leg.arr_t - leg.dep_t;
  const dur = `${Math.floor(durM / 60)}h${String(durM % 60).padStart(2, "0")}`;
  const crewOf = (ev) =>
    `Pairing #${ev.pairing}${ev.base ? ` · base ${ev.base}` : ""}${cls ? ` · ${cls} crew` : ""}`;
  const rows = [
    `<div><b>${edge.leg}</b> &nbsp; ${leg.dep} → ${leg.arr}</div>`,
    `<div>departs ${fmtT(leg.dep_t)} · arrives ${fmtT(leg.arr_t)} · block ${dur}</div>`,
    operator
      ? `<div>operated by <b>${crewOf(operator)}</b>` +
        (operator.type === "append"
          ? ` — joined via a <b>${CONN[operator.conn] || "sit"}</b> connection` +
            (operator.buffer != null ? ` (${operator.buffer} min ground time)` : "")
          : " — first leg of the pairing") + `</div>`
      : `<div>not operated by any crew${cutoff < trace.events.length ? " yet" : " in this episode (uncovered)"}</div>`,
    riders.length
      ? `<div>deadhead riders: ${riders.map(crewOf).join(" · ")}</div>` : "",
    operator?.reward
      ? `<div class="rterms">step reward: ` +
        Object.entries(operator.reward).filter(([k, v]) => k !== "total" && v !== 0)
          .map(([k, v]) => `${k} ${(+v).toFixed(2)}`).join(" · ") +
        ` · <b>total ${(operator.reward.total ?? 0).toFixed(2)}</b></div>` : "",
  ];
  $("flight-body").innerHTML = rows.filter(Boolean).join("");
}

function clearFlightDetails() {
  $("flight-body").innerHTML = FLIGHT_HINT;
}

/* -------------------------------------------------------------- playback */

function setCursor(i) {
  const trace = state.trace;
  if (!trace) return;
  state.cursor = Math.max(0, Math.min(i, trace.events.length));
  $("scrub").max = trace.events.length;
  $("scrub").value = state.cursor;
  $("step-label").textContent = `${state.cursor} / ${trace.events.length}`;
  const ev = trace.events[state.cursor - 1];
  if (ev) {
    const r = ev.reward || {};
    const conn = ev.type === "append" ? ` · ${CONN[ev.conn] || ""}` : "";
    $("step-info").innerHTML =
      `<b>${ev.type}</b> ${ev.leg || ""}${conn}${ev.dh ? " · deadhead" : ""} · pairing ${ev.pairing}` +
      ` <span class="rterms">` +
      Object.entries(r).filter(([k]) => k !== "total")
        .map(([k, v]) => `${k}: ${(+v).toFixed(2)}`).join(" · ") +
      ` · <b>total ${(r.total ?? 0).toFixed(2)}</b></span>`;
  } else $("step-info").textContent = "—";
  updateCounters(statsAt(state.cursor));
  if (state.kind === "solve") updateDecision(decisionAt(state.cursor));
  drawGraph();
}

function play(on) {
  state.playing = on;
  $("btn-play").textContent = on ? "⏸ Pause" : "▶ Play";
  clearInterval(state.timer);
  if (!on) return;
  if (state.trace && state.cursor >= state.trace.events.length) setCursor(0);
  const [interval, stride] = $("speed").value.split(":").map(Number);
  state.timer = setInterval(() => {
    if (!state.trace || state.cursor >= state.trace.events.length) return play(false);
    setCursor(state.cursor + (stride || 1));
  }, interval);
}

/* ------------------------------------------------------------ recordings */

function buildTrace() {
  const d = state.data;
  if (d.kind === "solve") {
    state.trace = {
      legs: d.legs, bases: d.bases, airports: d.airports,
      events: d.steps.map(s => s.event), steps: d.steps, summary: d.summary,
    };
  } else {
    const rep = d.replays[state.traceIdx] || d.replays[0];
    state.trace = rep ? { ...rep } : null;
  }
  state.useDelay = (state.trace?.summary?.nccs || 0) > 0;
}

function refreshTraceSelect() {
  const sel = $("trace-select");
  const training = state.kind === "training";
  sel.style.display = training ? "" : "none";
  if (!training) return;
  sel.innerHTML = state.data.replays.map((r, i) =>
    `<option value="${i}">${r.label || "episode"} ${r.episode} · coverage ${(100 * (r.summary?.coverage || 0)).toFixed(0)}%</option>`).join("");
  sel.value = state.traceIdx;
}

async function loadShow(id) {
  play(false);
  const entry = state.shows.find(s => s.id === id) || state.shows[0];
  $("show-blurb").textContent = entry.blurb || "";
  // Default caching, not force-cache: the host serves ETags, so a revisit
  // revalidates cheaply and a redeployed recording is picked up instead of a
  // stale copy being served forever.
  const res = await fetch(entry.file);
  if (!res.ok) { $("show-blurb").textContent = `could not load ${entry.file}`; return; }
  state.data = await res.json();
  state.kind = state.data.kind;
  state.traceIdx = 0;
  state.selected = null;
  clearFlightDetails();
  document.body.dataset.kind = state.kind;
  $("counters-title").textContent = state.kind === "solve" ? "Solution so far" : "Episode totals";
  refreshTraceSelect();
  buildTrace();
  // Every recording opens finished, with the whole month already drawn; Play
  // rewinds to the first decision and replays it (see play()).
  setCursor(state.trace.events.length);
  if (state.kind === "training") redrawCharts(); else updateDecision(null);
}

async function init() {
  $("show-blurb").textContent = "loading recordings…";
  let manifest;
  try {
    manifest = await (await fetch("data/manifest.json", { cache: "no-cache" })).json();
  } catch (e) {
    $("show-blurb").textContent = "could not load data/manifest.json";
    return;
  }
  state.shows = manifest.shows;
  const sel = $("show-select");
  sel.innerHTML = state.shows.map(s =>
    `<option value="${s.id}">${s.kind === "solve" ? "Solve" : "Training"} — ${s.title}</option>`).join("");
  sel.onchange = () => loadShow(sel.value);
  $("trace-select").onchange = (e) => {
    state.traceIdx = +e.target.value; buildTrace(); setCursor(state.trace.events.length);
  };
  $("graph").addEventListener("click", graphClick);
  $("btn-play").onclick = () => play(!state.playing);
  $("btn-end").onclick = () => { play(false); setCursor(state.trace?.events.length || 0); };
  $("speed").onchange = () => { if (state.playing) play(true); };
  $("scrub").oninput = (e) => { play(false); setCursor(+e.target.value); };
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key === " ") { e.preventDefault(); play(!state.playing); }
    else if (e.key === "ArrowRight") { play(false); setCursor(state.cursor + (e.shiftKey ? 25 : 1)); }
    else if (e.key === "ArrowLeft") { play(false); setCursor(state.cursor - (e.shiftKey ? 25 : 1)); }
    else if (e.key === "Escape" && state.selected) {
      state.selected = null;
      clearFlightDetails();
      drawGraph();
    }
  });
  window.addEventListener("resize", () => { redrawCharts(); drawGraph(); });
  await loadShow(state.shows[0].id);
}

init();
