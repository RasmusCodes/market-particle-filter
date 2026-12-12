// @ts-check
/**
 * Market Particle Filter terminal.  Mounts on #mpf-app; all data come from ../data/ (exported by
 * `python -m marketpf export`); the laboratory runs the JavaScript engine live.
 */
import { Chart, fmtNum, histogram, palette, watchTheme } from "./charts.js?v=20261201a";
import * as E from "./engine.js?v=20261201a";
import { CounterRNG } from "./rng.js?v=20261201a";

const DATA = new URL("../data/", import.meta.url);
const charts = [];
const $ = (sel, el = document) => /** @type {HTMLElement} */ (el.querySelector(sel));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : (100 * v).toFixed(d) + "%");
const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const badge = (dc) => `<span class="mpf-badge ${esc(dc)}">${esc(dc)}</span>`;
const ms = (d) => Date.parse(d + "T00:00:00Z");

async function getJSON(name) {
  const r = await fetch(new URL(name, DATA));
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return r.json();
}

function chart(host, opts) { const c = new Chart(host, opts); charts.push(c); return c; }

function table(rows, cols) {
  if (!rows || !rows.length) return `<p class="mpf-muted mpf-small">No rows.</p>`;
  const head = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => `<tr>${cols.map((c) => {
    const v = typeof c.get === "function" ? c.get(r) : r[c.key];
    const isNum = typeof v === "number";
    return `<td class="${isNum ? "num" : ""}">${isNum ? (c.fmt ? c.fmt(v) : fmtNum(v)) : esc(v ?? "–")}</td>`;
  }).join("")}</tr>`).join("");
  return `<div class="mpf-tablewrap"><table class="mpf-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

const TABS = [
  ["overview", "Overview"], ["lab", "Laboratory"], ["research", "Research"], ["fairvalue", "Fair value"],
  ["demand", "Demand"], ["math", "Mathematics"], ["data", "Data & API"], ["downloads", "Downloads"],
];

export async function mount(root) {
  root.classList.add("mpf");
  root.innerHTML = `
    <div class="mpf-head"><h2 class="mpf-title">Market Particle Filter</h2>
      <span class="mpf-sub">Nonlinear Bayesian state estimation for financial markets: sequential Monte Carlo from scratch,
      Kalman comparisons, timestamped multi-channel data.</span></div>
    <div class="mpf-tabs" role="tablist">${TABS.map(([id, l], i) => `<button class="mpf-tab" role="tab" id="mpf-tab-${id}"
      aria-controls="mpf-panel-${id}" aria-selected="${i === 0}" data-tab="${id}">${l}</button>`).join("")}</div>
    ${TABS.map(([id], i) => `<section class="mpf-panel" role="tabpanel" id="mpf-panel-${id}" aria-labelledby="mpf-tab-${id}" ${i ? "hidden" : ""}>
      <p class="mpf-loading">Loading...</p></section>`).join("")}`;
  let manifest = null;
  try { manifest = await getJSON("manifest.json"); } catch (e) { manifest = null; }
  const rendered = new Set();
  const show = async (id) => {
    root.querySelectorAll(".mpf-tab").forEach((b) => b.setAttribute("aria-selected", String(b.getAttribute("data-tab") === id)));
    root.querySelectorAll(".mpf-panel").forEach((p) => { p.hidden = p.id !== `mpf-panel-${id}`; });
    if (!rendered.has(id)) {
      rendered.add(id);
      const panel = $(`#mpf-panel-${id}`, root);
      try { await RENDER[id](panel, manifest); } catch (e) { panel.innerHTML = `<p class="mpf-fail">Could not load this tab: ${esc(e.message)}</p>`; console.error(e); }
    }
    charts.forEach((c) => c.draw());
    if (history.replaceState && root.dataset.hash !== "off") history.replaceState(null, "", `#${id}`);
  };
  root.querySelectorAll(".mpf-tab").forEach((b) => b.addEventListener("click", () => show(b.getAttribute("data-tab"))));
  root.querySelector(".mpf-tabs").addEventListener("keydown", (e) => {
    const ids = TABS.map((t) => t[0]);
    const cur = ids.indexOf(root.querySelector('.mpf-tab[aria-selected="true"]').getAttribute("data-tab"));
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const nxt = ids[(cur + (e.key === "ArrowRight" ? 1 : ids.length - 1)) % ids.length];
      show(nxt); $(`#mpf-tab-${nxt}`, root).focus();
    }
  });
  watchTheme(charts);
  const start = (location.hash || "").slice(1);
  await show(TABS.some((t) => t[0] === start) ? start : "overview");
}

// =================================================================================================== overview
async function renderOverview(panel, M) {
  const exps = M ? M.experiments : [];
  panel.innerHTML = `
    <div class="mpf-grid two">
      <div class="mpf-card"><h3>What this is</h3>
        <p>A laboratory for estimating hidden financial variables - fair value, volatility, demand, credit risk, liquidity -
        from noisy, incomplete, delayed and contradictory observations. The particle filters, resamplers and Kalman
        filters are written from scratch; production libraries are used only to check them.</p>
        <p>Every number on these pages carries its data class: ${badge("synthetic")} simulated with a known answer,
        ${badge("historical")} real data evaluated out of sample, ${badge("backtest")} simulated trading with costs.
        Nothing here is live trading, and no result is a recommendation.</p>
        <p class="mpf-small mpf-muted">Model version ${esc(M?.model_version ?? "?")} · results generated ${esc(M?.generated_at ?? "?")}</p></div>
      <div class="mpf-card"><h3>How to use the terminal</h3>
        <p><b>Laboratory</b>: run a particle filter in your browser, change the number of particles, the resampling rule
        and the noise, inject outliers or contradictory channels, and step through the particle cloud.</p>
        <p><b>Research</b>: nine experiments, each with its question, method, answer, the failures it found and the
        tables behind it. <b>Fair value</b> and <b>Demand</b> show the real-data applications. <b>Mathematics</b>
        derives every algorithm.</p></div>
    </div>
    <h3 style="margin:16px 0 8px">Research questions and answers</h3>
    <div class="mpf-grid two">${exps.map((x) => `
      <div class="mpf-card"><h3>${esc(x.id)} · ${esc(x.title)} ${badge(x.data_class)}</h3>
        <p class="mpf-answer">${esc(x.answer)}</p>
        <p class="mpf-small mpf-muted">run ${esc(x.run_id)} · ${esc(x.finished_at)} · ${num(x.runtime_seconds, 0)} s</p></div>`).join("")}
    </div>`;
}

// =================================================================================================== laboratory
const LAB_MODELS = {
  level: { label: "Local level (Kalman is exact)", state: "latent level",
    make: (p) => new E.LocalLevel({ sx: p.sx, sy: p.sy, m0: 0, s0: 1, family: p.ffam, nu: 4 }),
    truth: (p) => new E.LocalLevel({ sx: p.sx, sy: p.sy, m0: 0, s0: 1 }),
    obs: (t, X, rng, p) => X[0] + p.sy * rng.standardNormal(1)[0], kalman: true, defaults: { sx: 0.3, sy: 0.6 } },
  heavy: { label: "Level with outliers (heavy tails)", state: "latent level",
    make: (p) => new E.LocalLevel({ sx: p.sx, sy: p.sy, m0: 0, s0: 1, family: p.ffam, nu: 4 }),
    truth: (p) => new E.LocalLevel({ sx: p.sx, sy: p.sy, m0: 0, s0: 1 }),
    obs: (t, X, rng, p) => X[0] + p.sy * rng.standardNormal(1)[0], kalman: true, defaults: { sx: 0.3, sy: 0.4, out: 0.04, ffam: "student_t" } },
  sv: { label: "Stochastic volatility", state: "log variance h",
    make: (p) => new E.StochasticVolatility({ mu: -9, phi: 0.97, sigma: p.sx }),
    truth: (p) => new E.StochasticVolatility({ mu: -9, phi: 0.97, sigma: p.sx }),
    obs: (t, X, rng) => Math.exp(0.5 * X[0]) * rng.standardNormal(1)[0], kalman: false, defaults: { sx: 0.25, sy: 1 } },
  jump: { label: "Jump diffusion (re-ratings)", state: "latent level",
    make: (p) => new E.JumpDiffusion({ sigma: p.sx * 0.1, p: 0.03, sJ: 0.25, obsScale: p.sy * 0.1, family: p.ffam }),
    truth: (p) => new E.JumpDiffusion({ sigma: p.sx * 0.1, p: 0.03, sJ: 0.25, obsScale: p.sy * 0.1 }),
    obs: (t, X, rng, p) => X[0] + p.sy * 0.1 * rng.standardNormal(1)[0], kalman: true, defaults: { sx: 0.3, sy: 0.4 } },
  ungm: { label: "Nonlinear growth model (bimodal)", state: "x",
    make: () => new E.UNGM(), truth: () => new E.UNGM(),
    obs: (t, X, rng) => X[0] * X[0] / 20 + rng.standardNormal(1)[0], kalman: false, defaults: { sx: 1, sy: 1 } },
  two: { label: "Two contradictory channels", state: "latent level",
    make: (p) => new E.TwoChannel({ sx: p.sx * 0.1, scaleA: p.sy * 0.1, scaleB: p.sy * 0.1, family: p.ffam, nu: 4 }),
    truth: (p) => new E.TwoChannel({ sx: p.sx * 0.1, scaleA: p.sy * 0.1, scaleB: p.sy * 0.1 }),
    obs: (t, X, rng, p) => [X[0] + p.sy * 0.1 * rng.standardNormal(1)[0], X[0] + p.sy * 0.1 * rng.standardNormal(1)[0]],
    kalman: true, defaults: { sx: 0.3, sy: 0.4, ffam: "student_t", contra: 0.6 } },
};

async function renderLab(panel) {
  panel.innerHTML = `
  <div class="mpf-lab">
    <div class="mpf-controls" aria-label="Laboratory controls">
      <label for="lab-model">Model</label>
      <select id="lab-model">${Object.entries(LAB_MODELS).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join("")}</select>
      <label for="lab-N">Particles N <span class="mpf-val" id="lab-N-v"></span></label>
      <input type="range" id="lab-N" min="1" max="4.3" step="0.05" value="3">
      <label for="lab-scheme">Resampling</label>
      <select id="lab-scheme"><option>systematic</option><option>stratified</option><option>residual</option><option>multinomial</option></select>
      <label for="lab-tau">Resample when ESS &lt; τ·N <span class="mpf-val" id="lab-tau-v"></span></label>
      <input type="range" id="lab-tau" min="0" max="1" step="0.05" value="0.5">
      <label for="lab-sx">State noise <span class="mpf-val" id="lab-sx-v"></span></label>
      <input type="range" id="lab-sx" min="0.05" max="1" step="0.01" value="0.3">
      <label for="lab-sy">Observation noise <span class="mpf-val" id="lab-sy-v"></span></label>
      <input type="range" id="lab-sy" min="0.02" max="2" step="0.01" value="0.6">
      <label for="lab-ffam">Filter's noise model</label>
      <select id="lab-ffam"><option value="gaussian">Gaussian</option><option value="student_t">Student-t (4)</option></select>
      <label for="lab-out">Outlier rate <span class="mpf-val" id="lab-out-v"></span></label>
      <input type="range" id="lab-out" min="0" max="0.2" step="0.01" value="0">
      <label for="lab-contra">Channel B contradiction (steps 60-90) <span class="mpf-val" id="lab-contra-v"></span></label>
      <input type="range" id="lab-contra" min="0" max="1.5" step="0.05" value="0">
      <label for="lab-T">Steps T</label><input type="number" id="lab-T" min="20" max="400" value="150">
      <label for="lab-seed">Seed</label><input type="number" id="lab-seed" min="0" max="999999" value="7">
      <div class="mpf-btns"><button class="mpf-btn primary" id="lab-run">Run filter</button>
        <button class="mpf-btn" id="lab-play">Play</button><button class="mpf-btn" id="lab-step">Step</button></div>
      <label for="lab-t">Time step <span class="mpf-val" id="lab-t-v"></span></label>
      <input type="range" id="lab-t" min="0" max="149" step="1" value="149">
    </div>
    <div>
      <div class="mpf-kpis" id="lab-kpis"></div>
      <div class="mpf-card"><h3>Particle cloud, truth and posterior</h3><div id="lab-cloud"></div>
        <p class="mpf-small mpf-muted" id="lab-cloud-note"></p></div>
      <div class="mpf-grid two" style="margin-top:12px">
        <div class="mpf-card"><h3>Weights and posterior at step t</h3><div id="lab-weights"></div></div>
        <div class="mpf-card"><h3>Effective sample size and resampling</h3><div id="lab-ess"></div></div>
        <div class="mpf-card"><h3>Genealogy: ancestors of today's particles</h3><div id="lab-gen"></div>
          <p class="mpf-small mpf-muted" id="lab-gen-note"></p></div>
        <div class="mpf-card"><h3>Sequential log-likelihood</h3><div id="lab-ll"></div></div>
      </div>
      <div class="mpf-card" style="margin-top:12px"><h3>What to try</h3><ul class="mpf-small">
        <li>Local level, observation noise 0.05, τ = 0 (never resample): the ESS collapses to 1 within a few steps and the cloud stops tracking the truth.</li>
        <li>Observation noise 2, τ = 1 (always resample): weights were nearly equal anyway, so resampling only adds noise and the genealogy collapses to a handful of ancestors.</li>
        <li>Nonlinear growth model with N = 30, then N = 5,000: with few particles one of the two modes is lost.</li>
        <li>Level with outliers: switch the filter's noise model between Gaussian and Student-t and watch the posterior jump to (or ignore) each outlier.</li>
        <li>Two contradictory channels with Student-t noise: during steps 60-90 the posterior turns bimodal - the filter cannot tell which channel is right - while a Gaussian filter averages them.</li></ul></div>
    </div>
  </div>`;
  const C = {
    cloud: chart($("#lab-cloud", panel), { height: 300, xLabel: "t" }),
    weights: chart($("#lab-weights", panel), { height: 220, xLabel: "state" }),
    ess: chart($("#lab-ess", panel), { height: 220, xLabel: "t", yDomain: [0, 1.02] }),
    gen: chart($("#lab-gen", panel), { height: 220, xLabel: "t" }),
    ll: chart($("#lab-ll", panel), { height: 220, xLabel: "t" }),
  };
  const ids = ["N", "tau", "sx", "sy", "out", "contra", "t"];
  const val = (id) => /** @type {HTMLInputElement} */ ($(`#lab-${id}`, panel)).value;
  const setV = () => {
    $("#lab-N-v", panel).textContent = String(Math.round(10 ** Number(val("N"))));
    for (const id of ["tau", "sx", "sy", "out", "contra"]) $(`#lab-${id}-v`, panel).textContent = Number(val(id)).toFixed(2);
    $("#lab-t-v", panel).textContent = val("t");
  };
  ids.forEach((id) => $(`#lab-${id}`, panel).addEventListener("input", setV));
  let run = null, timer = null;
  const modelSel = /** @type {HTMLSelectElement} */ ($("#lab-model", panel));
  modelSel.addEventListener("change", () => {
    const d = LAB_MODELS[modelSel.value].defaults;
    /** @type {HTMLInputElement} */ ($("#lab-sx", panel)).value = String(d.sx);
    /** @type {HTMLInputElement} */ ($("#lab-sy", panel)).value = String(d.sy);
    /** @type {HTMLInputElement} */ ($("#lab-out", panel)).value = String(d.out ?? 0);
    /** @type {HTMLInputElement} */ ($("#lab-contra", panel)).value = String(d.contra ?? 0);
    /** @type {HTMLSelectElement} */ ($("#lab-ffam", panel)).value = d.ffam ?? "gaussian";
    setV(); doRun();
  });
  const doRun = () => {
    const key = modelSel.value, spec = LAB_MODELS[key];
    const p = { sx: Number(val("sx")), sy: Number(val("sy")), ffam: /** @type {HTMLSelectElement} */ ($("#lab-ffam", panel)).value,
      out: Number(val("out")), contra: Number(val("contra")) };
    const T = Math.max(20, Math.min(400, Number(val("T")) || 150)), seed = Number(val("seed")) || 0;
    const N = Math.round(10 ** Number(val("N")));
    const sim = E.simulate(spec.truth(p), T, seed, (t, X, rng) => spec.obs(t, X, rng, p));
    // outliers and contradictions (deterministic, from their own stream)
    const orng = new CounterRNG(seed, 11), ou = orng.random(T), os = orng.standardNormal(T);
    const scaleOut = key === "sv" ? 0 : (key === "ungm" ? 8 : p.sy * (key === "jump" || key === "two" ? 0.1 : 1) * 10);
    const y = sim.y.map((v, t) => {
      if (Array.isArray(v)) { const w = v.slice(); if (p.contra > 0 && t >= 60 && t < 90) w[1] += p.contra; if (ou[t] < p.out) w[0] += scaleOut * Math.sign(os[t]); return w; }
      return ou[t] < p.out && t > 3 ? v + scaleOut * Math.sign(os[t]) : v;
    });
    const t0 = performance.now();
    let res;
    try {
      res = E.bootstrapFilter(spec.make(p), y, { N, scheme: /** @type {HTMLSelectElement} */ ($("#lab-scheme", panel)).value,
        tau: Number(val("tau")), seed: seed + 1, keep: N <= 6000, quantiles: [0.05, 0.5, 0.95] });
    } catch (e) {
      $("#lab-kpis", panel).innerHTML = `<div class="mpf-kpi"><b class="mpf-fail">collapse</b><span>${esc(e.message)}: every particle has zero likelihood (try Student-t noise or more particles)</span></div>`;
      return;
    }
    const secs = (performance.now() - t0) / 1000;
    let kf = null, ekf = null, ukf = null;
    const m = spec.make(p);
    if (spec.kalman && m.kalman) kf = E.kalman1d(y, m.kalman());
    if (key === "two") kf = E.kalman1d(y, { F: 1, Q: (p.sx * 0.1) ** 2, H: 1, R: [E.noiseVariance(p.ffam, p.sy * 0.1, 4), E.noiseVariance(p.ffam, p.sy * 0.1, 4)], m0: 0, P0: 0.04 });
    if (key === "ungm") { ekf = E.ekfUNGM(y, m); ukf = E.ukfUNGM(y, m); }
    run = { key, spec, p, y, x: sim.x, res, kf, ekf, ukf, N, T, secs };
    const tIn = /** @type {HTMLInputElement} */ ($("#lab-t", panel));
    tIn.max = String(T - 1); tIn.value = String(T - 1); setV();
    drawLab(T - 1);
  };
  const drawLab = (t) => {
    if (!run) return;
    const { res, x, y, kf, ekf, ukf, N, T, key, spec } = run;
    const P = palette(panel);
    const ts = Array.from({ length: T }, (_, i) => i);
    const d = res.d;
    const truth = x.map((v) => v[0]);
    const mean = ts.map((i) => res.mean[i * d]), lo = ts.map((i) => res.q[0][i * d]), hi = ts.map((i) => res.q[2][i * d]);
    const rmse = (a) => Math.sqrt(a.reduce((s, v, i) => s + (v - truth[i]) ** 2, 0) / T);
    const lines = [{ x: ts, y: truth, color: P.ink, width: 1.2, dash: true, label: "truth" },
      { x: ts, y: mean, color: P.c[0], width: 1.8, label: "particle filter mean" }];
    const bands = [{ x: ts, lo, hi, color: P.c[0], alpha: 0.16, label: "90% posterior band" }];
    if (kf) { lines.push({ x: ts, y: Array.from(kf.mean), color: P.c[1], width: 1.4, label: key === "level" ? "Kalman (exact)" : "Kalman (Gaussian approx.)" }); }
    if (ekf) lines.push({ x: ts, y: Array.from(ekf.mean), color: P.c[1], width: 1.2, label: "EKF" });
    if (ukf) lines.push({ x: ts, y: Array.from(ukf.mean), color: P.c[3], width: 1.2, label: "UKF" });
    const dots = [];
    if (res.snaps) {
      const xs = [], ys = [], al = [];
      const cap = Math.max(1, Math.floor(N / 220));
      for (let s = 0; s <= t; s++) {
        const sn = res.snaps[s], cur = s === t;
        for (let i = 0; i < N; i += cap) { xs.push(s); ys.push(sn.X[i * d]); al.push(cur ? 0.9 : Math.min(0.5, 0.05 + 6 * sn.W[i] * N / N)); }
      }
      dots.push({ x: xs, y: ys, alpha: al, color: P.c[6], r: 1.2, label: "particles", noTip: true });
    }
    let obsDots;
    if (key === "sv") obsDots = { x: ts, y: y.map((v) => Math.log(v * v + 1e-12)), color: P.faint, a: 0.6, shape: "x", label: "log r² (observation)" };
    else if (key === "ungm") obsDots = null;
    else if (key === "two") { dots.push({ x: ts, y: y.map((v) => v[0]), color: P.c[2], a: 0.8, shape: "x", label: "channel A" }); obsDots = { x: ts, y: y.map((v) => v[1]), color: P.c[4], a: 0.8, shape: "x", label: "channel B" }; }
    else obsDots = { x: ts, y: y.map((v) => v), color: P.faint, a: 0.7, shape: "x", label: "observations" };
    if (obsDots) dots.push(obsDots);
    C.cloud.set({ lines, bands, dots, vlines: [{ x: t, color: P.accent }], label: "particle cloud" });
    $("#lab-cloud-note", panel).textContent = `${spec.state}; dots: particles (current step solid, past steps shaded by weight; at most ~220 shown per step).`;
    // weights at t
    if (res.snaps) {
      const sn = res.snaps[t];
      const xv = Array.from({ length: N }, (_, i) => sn.X[i * d]);
      const h = histogram(xv, sn.W, 50);
      const stride = Math.max(1, Math.floor(N / 600));
      const sx = [], sw = [];
      const wmax = Math.max(...sn.W);
      const hmax = Math.max(...h.y);
      for (let i = 0; i < N; i += stride) { sx.push(xv[i]); sw.push(sn.W[i] / wmax * hmax); }
      const lw = [{ x: [truth[t], truth[t]], y: [0, hmax * 1.05], color: P.ink, dash: true, label: "truth" }];
      if (kf) { const mu = kf.mean[t], sd = kf.sd[t]; const gx = h.x; lw.push({ x: gx, y: gx.map((g) => Math.exp(-0.5 * ((g - mu) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))), color: P.c[1], label: "Kalman posterior" }); }
      // weights peak where the new observation is; the posterior (histogram) sits between that and the prediction
      C.weights.set({ dots: [{ x: sx, y: sw, color: P.c[6], a: 0.35, r: 1.4, label: "particle weight vs position (scaled)", noTip: true }],
        bars: [{ x: h.x, y: h.y, width: h.width, color: P.c[0], alpha: 0.55, label: "posterior (weighted histogram)" }], lines: lw });
    } else {
      C.weights.set({ lines: [], label: "too many particles to store snapshots" });
    }
    const essF = Array.from(res.ess, (v) => v / N);
    const rs = ts.filter((i) => res.resampled[i]);
    C.ess.set({ lines: [{ x: ts, y: essF, color: P.c[0], label: "ESS / N" },
      ...(key === "jump" ? [{ x: ts, y: ts.map((i) => res.mean[i * d + 1]), color: P.c[7], label: "P(jump at t)" }] : [])],
    dots: [{ x: rs, y: rs.map(() => 0.01), color: P.c[1], r: 1.8, a: 0.9, label: "resampling event", noTip: true }],
    hlines: [{ y: Number(/** @type {HTMLInputElement} */ ($("#lab-tau", panel)).value), color: P.c[1], dash: true, label: "threshold τ" }],
    vlines: [{ x: t, color: P.accent }] });
    if (res.snaps && t > 0) {
      const G = E.lineages(res.snaps.slice(0, t + 1), 50);
      const gl = G.lines.map((path) => ({ x: path.map((_, s) => s), y: path.map((i, s) => res.snaps[s].X[i * d]), color: P.c[6], width: 0.8, alpha: 0.5, noTip: true }));
      C.gen.set({ lines: [...gl, { x: ts.slice(0, t + 1), y: truth.slice(0, t + 1), color: P.ink, dash: true, label: "truth" }] });
      const lag = (L) => (t - L >= 0 ? G.uniq[t - L] : null);
      $("#lab-gen-note", panel).textContent = `Distinct ancestors of the ${N.toLocaleString("en-US")} particles at step ${t}: `
        + [10, 25, 50, 100].filter((L) => t - L >= 0).map((L) => `${lag(L)} at ${L} steps back`).join(", ")
        + `; ${G.uniq[0]} at step 0. Delayed observations are evaluated on these ancestors.`;
    } else { C.gen.set({ lines: [] }); $("#lab-gen-note", panel).textContent = ""; }
    const cum = []; let s = 0; for (const v of res.loglikInc) { s += v; cum.push(s); }
    const llLines = [{ x: ts, y: cum, color: P.c[0], label: "particle estimate log p^(y_0:t)" }];
    if (kf && key === "level") { let k = 0; llLines.push({ x: ts, y: Array.from(kf.loglikInc, (v) => (k += v)), color: P.c[1], dash: true, label: "Kalman exact" }); }
    C.ll.set({ lines: llLines, vlines: [{ x: t, color: P.accent }] });
    const k = [
      ["log-likelihood (PF)", res.loglik.toFixed(2)],
      [kf ? (key === "level" ? "log-likelihood (Kalman, exact)" : "log-likelihood (Kalman approx.)") : "particles", kf ? kf.loglik.toFixed(2) : String(N)],
      ["RMSE vs truth (PF)", rmse(mean).toFixed(4)],
      [kf ? "RMSE vs truth (Kalman)" : ekf ? "RMSE (EKF / UKF)" : "—", kf ? rmse(Array.from(kf.mean)).toFixed(4) : ekf ? `${rmse(Array.from(ekf.mean)).toFixed(2)} / ${rmse(Array.from(ukf.mean)).toFixed(2)}` : "—"],
      ["resampling events", String(rs.length)], ["mean ESS / N", (essF.reduce((a, b) => a + b, 0) / T).toFixed(3)],
      ["ESS / N at t", essF[t].toFixed(3)], ["run time", `${(run.secs * 1000).toFixed(0)} ms`],
    ];
    $("#lab-kpis", panel).innerHTML = k.map(([a, b]) => `<div class="mpf-kpi"><b>${esc(b)}</b><span>${esc(a)}</span></div>`).join("");
  };
  $("#lab-run", panel).addEventListener("click", doRun);
  $("#lab-t", panel).addEventListener("input", () => { setV(); drawLab(Number(val("t"))); });
  $("#lab-step", panel).addEventListener("click", () => {
    const tIn = /** @type {HTMLInputElement} */ ($("#lab-t", panel));
    tIn.value = String((Number(tIn.value) + 1) % (Number(tIn.max) + 1)); setV(); drawLab(Number(tIn.value));
  });
  $("#lab-play", panel).addEventListener("click", (e) => {
    const btn = /** @type {HTMLButtonElement} */ (e.currentTarget);
    if (timer) { clearInterval(timer); timer = null; btn.textContent = "Play"; return; }
    btn.textContent = "Pause";
    const tIn = /** @type {HTMLInputElement} */ ($("#lab-t", panel));
    if (Number(tIn.value) >= Number(tIn.max)) tIn.value = "0";
    timer = setInterval(() => {
      const nx = Number(tIn.value) + 1;
      if (nx > Number(tIn.max)) { clearInterval(timer); timer = null; btn.textContent = "Play"; return; }
      tIn.value = String(nx); setV(); drawLab(nx);
    }, 70);
  });
  setV();
  doRun();
}

// =================================================================================================== research
const RESEARCH_VIEWS = {
  "E1-particles": (host, D, P) => {
    const a = D.web.a_summary || [], b = D.web.b_summary || [], c = D.web.c_summary || [];
    const g = document.createElement("div"); g.className = "mpf-grid two"; host.append(g);
    const mk = (title) => { const card = document.createElement("div"); card.innerHTML = `<h4>${title}</h4>`; const el = document.createElement("div"); card.append(el); g.append(card); return el; };
    const Ts = [...new Set(a.map((r) => r.T))];
    chart(mk("Error of the filtered mean (posterior sds) vs N, local level"), { height: 220, x: "log", y: "log", xLabel: "N" })
      .set({ lines: Ts.map((T, i) => ({ x: a.filter((r) => r.T === T).map((r) => r.N), y: a.filter((r) => r.T === T).map((r) => r.rel_rmse), color: P.c[i], markers: true, label: `T = ${T}` })) });
    chart(mk("Standard deviation of log-likelihood estimates vs N"), { height: 220, x: "log", y: "log", xLabel: "N" })
      .set({ lines: Ts.map((T, i) => ({ x: a.filter((r) => r.T === T).map((r) => r.N), y: a.filter((r) => r.T === T).map((r) => r.loglik_sd), color: P.c[i], markers: true, label: `T = ${T}` })), hlines: [{ y: 1, dash: true, label: "sd = 1" }] });
    const S = [...new Set(b.map((r) => r.sigma_y))];
    chart(mk("Informativeness: error vs N by observation noise"), { height: 220, x: "log", y: "log", xLabel: "N" })
      .set({ lines: S.map((s, i) => { const r = b.filter((q) => q.sigma_y === s); return { x: r.map((q) => q.N), y: r.map((q) => q.rel_rmse), color: P.c[i], markers: true, label: `σy = ${s} (KL ${num(r[0].kl_per_step, 2)})` }; }) });
    const Mods = [...new Set(c.map((r) => r.model))];
    chart(mk("Nonlinear models vs a 200,000-particle reference"), { height: 220, x: "log", y: "log", xLabel: "N" })
      .set({ lines: Mods.map((mm, i) => ({ x: c.filter((r) => r.model === mm).map((r) => r.N), y: c.filter((r) => r.model === mm).map((r) => r.rel_rmse), color: P.c[i + 3], markers: true, label: mm })) });
  },
  "E2-resampling": (host, D, P) => {
    const A = D.web.a || [], B = D.web.b_summary || [], Cc = D.web.c_summary || [];
    const g = document.createElement("div"); g.className = "mpf-grid two"; host.append(g);
    const mk = (title) => { const card = document.createElement("div"); card.innerHTML = `<h4>${title}</h4>`; const el = document.createElement("div"); card.append(el); g.append(card); return el; };
    const schemes = [...new Set(A.map((r) => r.scheme))];
    chart(mk("Variance added by one resampling, relative to Var(x)/N"), { height: 220, xLabel: "ESS / N before resampling" })
      .set({ lines: schemes.map((s, i) => { const r = A.filter((q) => q.scheme === s).sort((p, q) => p.ess_frac - q.ess_frac); return { x: r.map((q) => q.ess_frac), y: r.map((q) => q.added_var_rel), color: P.c[i], markers: true, label: s }; }) });
    const regimes = [...new Set(B.map((r) => r.regime))];
    chart(mk("Filter error vs resampling threshold τ (systematic)"), { height: 220, xLabel: "τ", y: "log" })
      .set({ lines: regimes.map((rg, i) => { const r = B.filter((q) => q.regime === rg && q.scheme === "systematic"); return { x: r.map((q) => q.tau), y: r.map((q) => q.rel_rmse), color: P.c[i], markers: true, label: rg }; }) });
    const bal = B.filter((q) => q.regime.startsWith("balanced") && q.scheme === "systematic");
    chart(mk("Distinct ancestors of today's 500 particles, by lag (balanced regime)"), { height: 220, xLabel: "τ" })
      .set({ lines: [["anc10", "10 steps back"], ["anc50", "50 steps back"], ["anc100", "100 steps back"]].map(([k, l], i) => ({ x: bal.map((q) => q.tau), y: bal.map((q) => q[k]), color: P.c[i], markers: true, label: l })) });
    const taus = [...new Set(Cc.map((r) => r.tau))];
    chart(mk("Delayed channel: error vs delay (vs augmented Kalman filter)"), { height: 220, xLabel: "delay (steps)" })
      .set({ lines: taus.map((tt, i) => { const r = Cc.filter((q) => q.tau === tt); return { x: r.map((q) => q.delay), y: r.map((q) => q.rel_rmse), color: P.c[i], markers: true, label: `τ = ${tt}` }; }) });
  },
  "E3-outliers": (host, D, P) => {
    const S = D.web.summary || [];
    const g = document.createElement("div"); g.className = "mpf-grid two"; host.append(g);
    const mk = (title) => { const card = document.createElement("div"); card.innerHTML = `<h4>${title}</h4>`; const el = document.createElement("div"); card.append(el); g.append(card); return el; };
    const filters = [...new Set(S.map((r) => r.filter))];
    chart(mk("RMSE vs outlier size (2% outliers)"), { height: 220, xLabel: "outlier size (noise sds)", y: "log" })
      .set({ lines: filters.map((f, i) => { const r = S.filter((q) => q.sweep === "size" && q.filter === f).sort((a, b) => a.k - b.k); return { x: r.map((q) => q.k), y: r.map((q) => q.rmse), color: P.c[i], markers: true, label: f }; }) });
    chart(mk("RMSE vs outlier rate (10-sd outliers)"), { height: 220, xLabel: "outlier rate", y: "log" })
      .set({ lines: filters.map((f, i) => { const r = S.filter((q) => q.sweep === "rate" && q.filter === f).sort((a, b) => a.eps - b.eps); return { x: r.map((q) => q.eps), y: r.map((q) => q.rmse), color: P.c[i], markers: true, label: f }; }) });
    const tb = document.createElement("div");
    tb.innerHTML = `<h4>Coverage of 90% intervals and weight collapse (2% outliers of 10 sds)</h4>` + table(S.filter((q) => q.sweep === "size" && q.k === 10),
      [{ label: "filter", key: "filter" }, { label: "RMSE", key: "rmse" }, { label: "RMSE after outlier", key: "rmse_after" }, { label: "90% coverage", key: "coverage90", fmt: (v) => pct(v) }, { label: "ESS<1% steps", key: "collapse", fmt: (v) => pct(v) }]);
    host.append(tb);
  },
  "E4-nonlinear": (host, D, P) => {
    const R = D.web.ratios || [];
    const g = document.createElement("div"); g.className = "mpf-grid three"; host.append(g);
    const dials = [...new Set(R.map((r) => r.dial))];
    for (const dial of dials) {
      const card = document.createElement("div"); card.innerHTML = `<h4>${esc(dial)}: RMSE(Kalman-type) / RMSE(PF)</h4>`; const el = document.createElement("div"); card.append(el); g.append(card);
      const ks = [...new Set(R.filter((r) => r.dial === dial).map((r) => r.kalman_type))];
      const lvl = R.filter((r) => r.dial === dial).map((r) => r.level);
      const single = new Set(lvl).size === 1;
      chart(el, { height: 190, xLabel: dial === "tails" ? "Student-t ν" : "level" }).set(single
        ? { bars: ks.map((k, i) => ({ x: [i], y: [R.find((r) => r.dial === dial && r.kalman_type === k).rmse_ratio], width: 0.6, color: P.c[i], label: k })), hlines: [{ y: 1, dash: true }] }
        : { lines: ks.map((k, i) => { const r = R.filter((q) => q.dial === dial && q.kalman_type === k).sort((a, b) => a.level - b.level); return { x: r.map((q) => q.level), y: r.map((q) => q.rmse_ratio), color: P.c[i], markers: true, label: k }; }), hlines: [{ y: 1, dash: true, label: "equal" }] });
    }
  },
  "E5-fusion": (host, D, P) => {
    const A = D.web.a_summary || [], BC = D.web.bc_summary || [];
    const g = document.createElement("div"); g.className = "mpf-grid two"; host.append(g);
    const mk = (title) => { const card = document.createElement("div"); card.innerHTML = `<h4>${title}</h4>`; const el = document.createElement("div"); card.append(el); g.append(card); return el; };
    const ex = A.filter((r) => r.filter !== "particle filter");
    chart(mk("Fair-value error (RMSE, log points) by channel set"), { height: 220, xFmt: (v) => "" })
      .set({ bars: ex.map((r, i) => ({ x: [i], y: [r.rmse], width: 0.7, color: P.c[i], label: r.variant })) });
    chart(mk("Coverage of 90% intervals by channel set"), { height: 220, xFmt: (v) => "", yDomain: [0.4, 1] })
      .set({ bars: ex.map((r, i) => ({ x: [i], y: [r.coverage90], width: 0.7, color: P.c[i], label: r.variant })), hlines: [{ y: 0.9, dash: true, label: "nominal 90%" }] });
    const k4 = BC.filter((r) => r.K === 4);
    const mods = [...new Set(k4.map((r) => r.model))];
    chart(mk("Correlated anchor errors: coverage of 90% intervals (K = 4)"), { height: 220, xLabel: "error correlation ρ", yDomain: [0.5, 1] })
      .set({ lines: mods.map((mm, i) => { const r = k4.filter((q) => q.model === mm).sort((a, b) => a.rho - b.rho); return { x: r.map((q) => q.rho), y: r.map((q) => q.coverage90), color: P.c[i], markers: true, label: mm }; }), hlines: [{ y: 0.9, dash: true }] });
    const ind = BC.filter((r) => r.rho === 0 && r.model === "correct").sort((a, b) => a.K - b.K);
    chart(mk("Independent anchors: error vs number of anchors"), { height: 220, xLabel: "K anchors" })
      .set({ lines: [{ x: ind.map((r) => r.K), y: ind.map((r) => r.rmse), color: P.c[0], markers: true, label: "RMSE" }, { x: ind.map((r) => r.K), y: ind.map((r) => r.post_sd), color: P.c[1], markers: true, label: "posterior sd" }] });
  },
  "E6-volatility": (host, D, P) => {
    const W = D.web;
    const el = document.createElement("div"); host.append(el);
    const xs = (W.dates || []).map(ms);
    chart(el, { height: 260, x: "time", yLabel: "annualized vol, %" }).set({
      bands: [{ x: xs, lo: W.sv_q05, hi: W.sv_q95, color: P.c[0], alpha: 0.18, label: "SV-t posterior 90%" }],
      lines: [{ x: xs, y: W.sv_median, color: P.c[0], label: "SV-t posterior median" }, { x: xs, y: W.garch, color: P.c[1], width: 1.1, label: "GARCH(1,1)" }],
      dots: [{ x: xs, y: W.abs_ret, color: P.faint, a: 0.35, r: 1, label: "|return| (annualized)", noTip: true }] });
    const tb = document.createElement("div");
    tb.innerHTML = `<h4>Out-of-sample scores, 2005-2026 (one step ahead, frozen parameters)</h4>` + table(W.scores,
      [{ label: "model", key: "model" }, { label: "log score / day", key: "mean_logscore", fmt: (v) => v.toFixed(4) }, { label: "QLIKE", key: "mean_qlike", fmt: (v) => v.toFixed(3) },
        { label: "90% coverage", key: "coverage90", fmt: (v) => pct(v) }, { label: "DM t vs GARCH (log score; <0 = better)", key: "dm_logscore_vs_garch_t", fmt: (v) => v.toFixed(2) },
        { label: "p", key: "dm_logscore_vs_garch_p", fmt: (v) => v.toFixed(3) }, { label: "Holm p", key: "dm_logscore_vs_garch_p_holm", fmt: (v) => v.toFixed(3) },
        { label: "DM t (QLIKE)", key: "dm_qlike_vs_garch_t", fmt: (v) => v.toFixed(2) }, { label: "Holm p (QLIKE)", key: "dm_qlike_vs_garch_p_holm", fmt: (v) => v.toFixed(3) }]);
    host.append(tb);
  },
  "E7-fairvalue": (host, D) => {
    const s = D.summary || {};
    const fs = (s.forecast_scores || []).filter((r) => [13, 52].includes(r.h));
    const tb = document.createElement("div");
    const vs = (s.variants_vs_price_only || []).filter((r) => [13, 52].includes(r.h));
    tb.innerHTML = `<h4>Do extra channels improve the model's own forecasts? Each variant vs price only</h4>` + table(vs,
      [{ label: "variant", key: "variant" }, { label: "h (weeks)", key: "h", fmt: (v) => String(v) }, { label: "CRPS − price only", key: "crps_diff_vs_price_only", fmt: (v) => v.toFixed(4) },
        { label: "DM t", key: "dm_t", fmt: (v) => v.toFixed(2) }, { label: "p", key: "p_value", fmt: (v) => v.toFixed(3) },
        { label: "Holm p", key: "p_value_holm", fmt: (v) => v.toFixed(3) }])
      + `<h4>Price forecasts from the fair-value posterior vs a random walk, 2019-2026</h4>` + table(fs,
      [{ label: "variant", key: "variant" }, { label: "h (weeks)", key: "h", fmt: (v) => String(v) }, { label: "CRPS", key: "crps", fmt: (v) => v.toFixed(4) },
        { label: "90% coverage", key: "coverage90", fmt: (v) => pct(v) }, { label: "CRPS − RW", key: "crps_diff_vs_rw", fmt: (v) => v.toFixed(4) }, { label: "DM p", key: "p_value", fmt: (v) => v.toFixed(3) },
        { label: "Holm p", key: "p_value_holm", fmt: (v) => v.toFixed(3) }])
      + `<p class="mpf-small mpf-muted">Holm p: adjusted for every variant and horizon compared with the same baseline; "better" or "worse" in the answer needs it below 0.05.</p>`
      + `<h4>Does the value gap predict returns? (weekly rank IC, Newey-West t)</h4>` + table(s.ic || [],
        [{ label: "signal", key: "signal" }, { label: "h", key: "h", fmt: (v) => String(v) }, { label: "weeks", key: "n_weeks", fmt: (v) => String(v) }, { label: "mean IC", key: "mean_ic", fmt: (v) => v.toFixed(3) }, { label: "NW t", key: "nw_t", fmt: (v) => v.toFixed(2) }, { label: "IC > 0", key: "share_positive", fmt: (v) => pct(v, 0) }])
      + `<h4>Quintile spread (most minus least undervalued), 4-week holding</h4>` + table(s.spread || [],
        [{ label: "signal", key: "signal" }, { label: "rebalances", key: "rebalances", fmt: (v) => String(v) }, { label: "gross / 4w", key: "gross_mean_4w", fmt: (v) => pct(v, 2) }, { label: "net of 40 bp", key: "net_mean_4w", fmt: (v) => pct(v, 2) }, { label: "t (gross)", key: "t_gross", fmt: (v) => v.toFixed(2) }, { label: "annualized net", key: "annualized_net", fmt: (v) => pct(v, 1) }])
      + (s.fundamentals_source_comparison ? `<h4>First-reported SEC fundamentals vs Compustat's stored values (frozen earlier run)</h4>` + table(s.fundamentals_source_comparison,
        [{ label: "metric", key: "metric" }, { label: "SEC first reported", key: "sec_first_reported", fmt: (v) => v.toFixed(4) }, { label: "Compustat", key: "compustat_reference", fmt: (v) => v.toFixed(4) }]) : "")
      + (s.parameter_sensitivity ? `<h4>The data or the estimate? Each variant vs price only, for both fundamentals sources and three parameter fits (13 weeks)</h4>` + table(s.parameter_sensitivity.filter((r) => r.h === 13),
        [{ label: "fundamentals", key: "fundamentals" }, { label: "parameters", key: "parameters" }, { label: "variant", key: "variant" }, { label: "CRPS (13 weeks)", key: "crps", fmt: (v) => v.toFixed(4) },
          { label: "− price only", key: "crps_diff_vs_price_only", fmt: (v) => v.toFixed(4) }, { label: "DM t", key: "dm_t", fmt: (v) => v.toFixed(2) }, { label: "p", key: "p_value", fmt: (v) => v.toFixed(3) },
          { label: "Holm p", key: "p_value_holm", fmt: (v) => v.toFixed(3) }])
        + `<p class="mpf-small mpf-muted">Holm p here: within each combination of fundamentals and parameters (3 variants × 2 horizons against its own price-only forecasts).</p>` : "");
    host.append(tb);
  },
  "E9-credit": (host, D, P) => {
    const W = D.web;
    const el = document.createElement("div"); host.append(el);
    const xs = (W.weeks || []).map(ms);
    chart(el, { height: 260, x: "time", yDomain: [0, 1], yFmt: (v) => (100 * v).toFixed(0) + "%" }).set({
      bands: [{ x: xs, lo: W.pd_q05, hi: W.pd_q95, color: P.c[7], alpha: 0.2, label: "posterior 90% band" }],
      lines: [{ x: xs, y: W.pd_median, color: P.c[7], label: "one-year PD, posterior median" },
        { x: xs, y: W.pd_naive, color: P.c[0], width: 1.1, dash: true, label: "deterministic Merton inversion" }],
      vlines: [{ x: ms("2025-06-30"), color: P.ink, dash: true }] });
    const note = document.createElement("p");
    note.className = "mpf-small mpf-muted";
    note.textContent = "Dashed vertical line: end of June 2025, when the company filed its prepackaged Chapter 11. One firm chosen because it failed - an illustration of the method, not a test of default prediction.";
    host.append(note);
    const tb = document.createElement("div");
    tb.innerHTML = `<h4>Profile likelihood used to estimate asset volatility and trading noise (2018-2021)</h4>` + table(
      (W.profile || []).slice().sort((a, b) => b.loglik - a.loglik).slice(0, 8),
      [{ label: "σA", key: "sigma_A", fmt: (v) => v.toFixed(2) }, { label: "noise δ", key: "delta", fmt: (v) => v.toFixed(3) }, { label: "log-likelihood", key: "loglik", fmt: (v) => v.toFixed(1) }]);
    host.append(tb);
  },
  "E8-demand": (host, D) => {
    const tb = document.createElement("div");
    tb.innerHTML = `<h4>Nowcasts of year-on-year revenue growth (first-reported SEC values) the week before each first public disclosure, 2019-2026</h4>` + table(D.web.scores || [],
      [{ label: "variant", key: "variant" }, { label: "filter", key: "filter" }, { label: "n", key: "n", fmt: (v) => String(v) }, { label: "RMSE (pp)", key: "rmse_pp", fmt: (v) => v.toFixed(2) },
        { label: "MAE (pp)", key: "mae_pp", fmt: (v) => v.toFixed(2) }, { label: "80% coverage", key: "coverage80", fmt: (v) => pct(v) }, { label: "DM t vs AR(1)", key: "dm_t_vs_ar1", fmt: (v) => v.toFixed(2) }, { label: "p", key: "p_vs_ar1", fmt: (v) => v.toFixed(3) },
        { label: "p vs revenue only", key: "p_vs_revenue_only", fmt: (v) => v.toFixed(3) }])
      + (D.web.source_comparison ? `<h4>The same evaluation on first-reported SEC values and on Compustat's stored values</h4>` + table(D.web.source_comparison,
        [{ label: "variant", key: "variant" }, { label: "filter", key: "filter" }, { label: "RMSE, SEC (pp)", key: "rmse_pp_sec", fmt: (v) => v.toFixed(2) }, { label: "RMSE, Compustat (pp)", key: "rmse_pp_compustat", fmt: (v) => v.toFixed(2) },
          { label: "p vs AR(1), SEC", key: "p_vs_ar1_sec", fmt: (v) => v.toFixed(3) }, { label: "p vs AR(1), Compustat", key: "p_vs_ar1_compustat", fmt: (v) => v.toFixed(3) }, { label: "n (SEC / Compustat)", get: (r) => `${r.n_sec ?? "–"} / ${r.n_compustat ?? "–"}` }]) : "")
      + `<h4>Calibration regressions (training window)</h4>` + table(D.web.calibration || [],
        [{ label: "channel", key: "channel" }, { label: "on", key: "on" }, { label: "slope", key: "slope", fmt: (v) => v.toFixed(3) }, { label: "residual sd", key: "resid_sd", fmt: (v) => v.toFixed(4) }, { label: "n", key: "n", fmt: (v) => String(v) }]);
    host.append(tb);
  },
};

async function renderResearch(panel, M) {
  const exps = M ? M.experiments : [];
  panel.innerHTML = `<div class="mpf-row" style="margin-bottom:10px"><label for="res-sel" class="mpf-muted">Experiment</label>
    <select id="res-sel">${exps.map((x) => `<option value="${esc(x.id)}">${esc(x.id)} · ${esc(x.title)}</option>`).join("")}</select></div><div id="res-body"></div>`;
  const body = $("#res-body", panel);
  const load = async (id) => {
    body.innerHTML = `<p class="mpf-loading">Loading ${esc(id)}...</p>`;
    const D = await getJSON(`experiments/${id}.json`);
    const P = palette(panel);
    body.innerHTML = `<div class="mpf-card"><h3>${esc(D.id)} · ${esc(D.title)} ${badge(D.data_class)}</h3>
      <p><b>Question.</b> ${esc(D.question)}</p><p><b>Method.</b> ${esc(D.method)}</p>
      <p class="mpf-answer"><b>Answer.</b> ${esc(D.answer.text)}</p>
      ${(D.notes || []).map((n) => `<div class="mpf-note">${esc(n)}</div>`).join("")}
      <div id="res-view"></div>
      <p class="mpf-small mpf-muted">run ${esc(D.run_id)} · model ${esc(D.model_version)} · finished ${esc(D.finished_at)} · ${num(D.runtime_seconds, 0)} s · config ${esc(D.config_hash)}
      · tables: ${(D.downloads || []).map((f) => `<a href="${esc(new URL(f, DATA).href)}" download>${esc(f.split("/").pop())}</a>`).join(", ") || "–"}</p></div>`;
    const view = $("#res-view", body);
    if (RESEARCH_VIEWS[id]) RESEARCH_VIEWS[id](view, D, P);
    charts.forEach((c) => c.draw());
  };
  const sel = /** @type {HTMLSelectElement} */ ($("#res-sel", panel));
  sel.addEventListener("change", () => load(sel.value));
  const want = new URLSearchParams(location.search).get("exp");          // deep link: ?exp=E9-credit#research
  const first = exps.find((x) => x.id === want) ? want : exps[0]?.id;
  if (first) { sel.value = first; await load(first); }
}

// =================================================================================================== fair value
async function renderFairValue(panel) {
  const D = await getJSON("experiments/E7-fairvalue.json");
  const S = D.web.showcase || {};
  const names = Object.keys(S);
  const fs = (D.summary.forecast_scores || []);
  const g = (v, h, c) => (fs.find((r) => r.variant === v && r.h === h) || {})[c];
  const dRw = g("all channels", 13, "crps_diff_vs_rw"), pRw = g("all channels", 13, "p_value");
  const verdict = dRw > 0 && pRw < 0.05 ? "the mean reversion it assumes did not show up in that period"
    : dRw < 0 && pRw < 0.05 ? "better than the random walk, though no investment edge follows from that alone"
      : "not significantly different from the random walk";
  panel.innerHTML = `
    <div class="mpf-note"><b>Read this first.</b> The fair value below is the latent value implied by the model's
    measurement equations (price with mean-reverting mispricing, analyst targets with a persistent optimism error,
    sales and earnings anchors at the company's own trailing median multiples, from revenue and net income as first
    filed with the SEC). It is not intrinsic value and not a price target. Out of sample (2019-2026, 53 large caps)
    this model's 13-week price forecasts scored a CRPS of ${num(g("all channels", 13, "crps"), 4)} against
    ${num(g("random walk", 13, "crps"), 4)} for a random walk (DM p ${num(pRw, 3)}), and its 52-week 90% intervals
    covered ${pct(g("all channels", 52, "coverage90"), 0)}: ${verdict}. Use the posterior as a disciplined summary of
    what the channels say, not as a forecast.</div>
    <div class="mpf-row" style="margin:8px 0"><label for="fv-sel" class="mpf-muted">Company</label>
      <select id="fv-sel">${names.map((n) => `<option>${esc(n)}</option>`).join("")}</select>
      <span class="mpf-small mpf-muted" id="fv-asof"></span></div>
    <div class="mpf-kpis" id="fv-kpis"></div>
    <div class="mpf-card"><h3>Price and fair-value posterior (heavy-tailed particle filter, weekly)</h3><div id="fv-fan"></div></div>
    <div class="mpf-grid two" style="margin-top:12px">
      <div class="mpf-card"><h3>Probability that the price is below fair value</h3><div id="fv-prob"></div></div>
      <div class="mpf-card"><h3>Posterior of log(fair value / price) on the last date</h3><div id="fv-hist"></div></div>
      <div class="mpf-card"><h3>Scenario probabilities under the model</h3><div id="fv-scen"></div></div>
      <div class="mpf-card"><h3>Sensitivity to each channel</h3><div id="fv-sens"></div></div>
    </div>
    <p class="mpf-small mpf-muted">Prices: Compustat daily via WRDS, split-adjusted weekly closes shown for illustration. Analyst
    targets (I/B/E/S) enter the model but their values are not redistributed here. Anchor dots: the price at which the
    stock would trade at its own trailing five-year median price/sales or price/earnings multiple, using revenue and
    net income as first filed with the SEC, from the 10-Q/10-K acceptance time.</p>`;
  const C = { fan: chart($("#fv-fan", panel), { height: 300, x: "time", y: "log", yLabel: "USD (log scale)" }),
    prob: chart($("#fv-prob", panel), { height: 210, x: "time", yDomain: [0, 1] }),
    hist: chart($("#fv-hist", panel), { height: 210, xLabel: "log(V / P)" }) };
  const draw = (tk) => {
    const s = S[tk], P = palette(panel);
    const xs = s.dates.map(ms), price = s.log_price.map(Math.exp), q = (k) => s.fv_q[k].map(Math.exp);
    const anchors = [];
    [["sales", P.c[2]], ["earnings", P.c[4]]].forEach(([k, col]) => {
      const a = s.anchor_obs[k] || []; const ax = [], ay = [];
      a.forEach((v, i) => { if (v !== null) { ax.push(xs[i]); ay.push(price[i] * Math.exp(v)); } });
      anchors.push({ x: ax, y: ay, color: col, r: 2.4, a: 0.9, label: `${k} anchor` });
    });
    C.fan.set({ bands: [{ x: xs, lo: q("0.05"), hi: q("0.95"), color: P.c[0], alpha: 0.13, label: "fair value 90%" },
      { x: xs, lo: q("0.25"), hi: q("0.75"), color: P.c[0], alpha: 0.2, label: "fair value 50%" }],
    lines: [{ x: xs, y: q("0.5"), color: P.c[0], label: "fair value median" }, { x: xs, y: price, color: P.ink, width: 1.3, label: "price" }],
    dots: anchors });
    C.prob.set({ lines: [{ x: xs, y: s.p_below, color: P.c[0], label: "P(price < fair value)" }], hlines: [{ y: 0.5, dash: true }] });
    const hh = s.posterior_gap_hist, cx = hh.edges.slice(0, -1).map((e, i) => (e + hh.edges[i + 1]) / 2), wd = hh.edges[1] - hh.edges[0];
    C.hist.set({ bars: [{ x: cx, y: hh.weights.map((w) => w / wd), width: wd, color: P.c[0], alpha: 0.6, label: "posterior density" }], vlines: [{ x: 0, color: P.ink, dash: true }] });
    const sm = s.summary;
    $("#fv-asof", panel).textContent = `weekly step ending ${s.as_of} (uses the last close available that week)`;
    $("#fv-kpis", panel).innerHTML = [["price", `$${num(sm.price, 2)}`], ["fair value, median", `$${num(sm.fair_value_median, 2)}`],
      ["50% interval", `$${num(sm.ci50[0], 0)} – $${num(sm.ci50[1], 0)}`], ["95% interval", `$${num(sm.ci95[0], 0)} – $${num(sm.ci95[1], 0)}`],
      ["P(price < value)", pct(sm.p_price_below_value, 1)], ["median gap", pct(sm.gap_median, 1)]]
      .map(([a, b]) => `<div class="mpf-kpi"><b>${esc(b)}</b><span>${esc(a)}</span></div>`).join("");
    const sc = s.scenarios;
    const hz = [13, 26, 52];
    $("#fv-scen", panel).innerHTML = table(hz.map((h) => ({ h: `${h} weeks`, d10: sc[`P(drop>10% at ${h}w)`], d20: sc[`P(drop>20% at ${h}w)`], d30: sc[`P(drop>30% at ${h}w)`],
      med: sc[`median_return_${h}w`], q05: sc[`q05_return_${h}w`], q95: sc[`q95_return_${h}w`] })),
    [{ label: "horizon", key: "h" }, { label: "P(fall >10%)", key: "d10", fmt: (v) => pct(v) }, { label: "P(fall >20%)", key: "d20", fmt: (v) => pct(v) }, { label: "P(fall >30%)", key: "d30", fmt: (v) => pct(v) },
      { label: "median return", key: "med", fmt: (v) => pct(v) }, { label: "5% – 95%", get: (r) => `${pct(r.q05, 0)} to ${pct(r.q95, 0)}` }]) +
      `<p class="mpf-small mpf-muted">Model probabilities only: ${dRw > 0 && pRw < 0.05 ? "the out-of-sample tests above show this model's horizon forecasts lose to a random walk" : "they are not a forecast that has been shown to beat simpler ones"}.</p>`;
    $("#fv-sens", panel).innerHTML = table(s.sensitivity, [{ label: "variant", key: "variant" }, { label: "FV median", key: "fair_value_median", fmt: (v) => "$" + v.toFixed(2) },
      { label: "shift vs all", key: "shift_vs_all", fmt: (v) => pct(v, 1) }, { label: "50% interval", get: (r) => `$${num(r.ci50_low, 0)}–${num(r.ci50_high, 0)}` }, { label: "P(P < V)", key: "p_price_below_value", fmt: (v) => pct(v, 1) }]);
  };
  const sel = /** @type {HTMLSelectElement} */ ($("#fv-sel", panel));
  sel.addEventListener("change", () => draw(sel.value));
  if (names.length) draw(names[0]);
}

// =================================================================================================== demand
async function renderDemand(panel) {
  const D = await getJSON("experiments/E8-demand.json");
  const tracks = D.web.tracks || {};
  const names = Object.keys(tracks);
  panel.innerHTML = `<p class="mpf-answer">${esc(D.answer.text)}</p>
    <div class="mpf-row" style="margin:8px 0"><label for="dm-sel" class="mpf-muted">Company</label>
    <select id="dm-sel">${names.map((n) => `<option>${esc(n)}</option>`).join("")}</select></div>
    <div class="mpf-card"><h3>Latent demand growth (year on year) with reported revenue growth and the week-before nowcasts</h3><div id="dm-chart"></div>
    <p class="mpf-small mpf-muted">Band: Kalman posterior ±2 sd of the weekly demand-growth state, all channels. Dots: year-on-year revenue growth as first filed with the SEC (like for like), at its first public disclosure (the earnings announcement, or the 10-Q/10-K if that came first); crosses: the nowcast made the week before. The filter itself learns each quarter's revenue only when the 10-Q/10-K is accepted.</p></div>
    <div class="mpf-card" style="margin-top:12px"><h3>Scores</h3><div id="dm-scores"></div></div>`;
  const ch = chart($("#dm-chart", panel), { height: 300, x: "time", yFmt: (v) => (100 * v).toFixed(0) + "%" });
  $("#dm-scores", panel).innerHTML = table(D.web.scores || [], [{ label: "variant", key: "variant" }, { label: "filter", key: "filter" }, { label: "RMSE (pp)", key: "rmse_pp", fmt: (v) => v.toFixed(2) }, { label: "80% coverage", key: "coverage80", fmt: (v) => pct(v) }, { label: "p vs AR(1)", key: "p_vs_ar1", fmt: (v) => v.toFixed(3) }, { label: "p vs revenue only", key: "p_vs_revenue_only", fmt: (v) => v.toFixed(3) }]);
  const draw = (tk) => {
    const t = tracks[tk], P = palette(panel), xs = t.dates.map(ms);
    const rel = t.releases;
    ch.set({ bands: [{ x: xs, lo: t.mean.map((m, i) => m - 2 * t.sd[i]), hi: t.mean.map((m, i) => m + 2 * t.sd[i]), color: P.c[0], alpha: 0.16, label: "±2 sd" }],
      lines: [{ x: xs, y: t.mean, color: P.c[0], label: "demand growth (posterior mean)" },
        { x: rel.map((r) => ms(r.date)), y: rel.map((r) => r.actual), color: P.ink, width: 0, markers: true, label: "reported YoY revenue growth" },
        { x: rel.map((r) => ms(r.date)), y: rel.map((r) => r.nowcast), color: P.c[1], width: 0, markers: true, label: "nowcast (week before)" }],
      hlines: [{ y: 0, dash: true }] });
  };
  const sel = /** @type {HTMLSelectElement} */ ($("#dm-sel", panel));
  sel.addEventListener("change", () => draw(sel.value));
  if (names.length) draw(names.includes("AAOI") ? "AAOI" : names[0]);
  if (names.includes("AAOI")) sel.value = "AAOI";
}

// =================================================================================================== math, data, downloads
async function renderMath(panel) {
  const r = await fetch(new URL("math.html", DATA));
  const html = r.ok ? await r.text() : "<p>Mathematics not exported.</p>";
  panel.innerHTML = `<div class="mpf-math">${html}</div>`;
}

async function renderData(panel, M) {
  const ds = M?.datasets || [];
  panel.innerHTML = `<div class="mpf-card"><h3>Data provenance</h3>
    <p class="mpf-small">Every real observation is stored with the time it refers to and the time it became public; filters see
    a value only from its availability time on. Licensed vendor data are used locally and never redistributed raw.</p>
    ${table(ds, [{ label: "dataset", key: "name" }, { label: "source", key: "source" }, { label: "license", key: "license" }, { label: "timestamp basis", key: "timestamp_basis" },
      { label: "coverage", key: "coverage" }, { label: "rows", key: "rows", fmt: (v) => v.toLocaleString("en-US") }])}</div>
    <div class="mpf-grid two" style="margin-top:12px">
      <div class="mpf-card"><h3>Timestamp rules</h3>${table(Object.entries(M?.timestamp_bases || {}).map(([k, v]) => ({ k, v })), [{ label: "basis", key: "k" }, { label: "meaning", key: "v" }])}</div>
      <div class="mpf-card"><h3>Machine-readable integration</h3><ul class="mpf-small">
        <li><code>project.json</code> and <code>rts.yaml</code>: project metadata for the central platform</li>
        <li><code>results/experiments/&lt;ID&gt;/result.json</code>: schema <code>marketpf.experiment-result/1</code> with run id, model version, config hash, timestamps and data provenance</li>
        <li><code>results/experiments/&lt;ID&gt;/qros-run.json</code>: quant-research-os run manifest</li>
        <li><code>results/rts_experiments.json</code>: experiment index for the quant terminal</li>
        <li>REST API (optional): <code>python -m marketpf serve</code> → <code>/experiments</code>, <code>/experiments/{id}</code>, <code>/filter/run</code>, <code>/schemas</code></li></ul>
        <p class="mpf-small mpf-muted">Schemas: ${(M?.schemas || []).map((s) => `<a href="${esc(new URL(s, DATA).href)}">${esc(s.split("/").pop())}</a>`).join(", ")}</p></div></div>`;
}

async function renderDownloads(panel, M) {
  const files = M?.downloads || [];
  panel.innerHTML = `<div class="mpf-card"><h3>Downloadable results</h3><p class="mpf-small">Standardized CSV and JSON
    files with experiment identifiers, model version and timestamps. Synthetic and open-data results are complete; results
    on licensed data are published as derived summaries only.</p>
    ${table(files.map((f) => ({ ...f, link: f.path })), [{ label: "file", get: (r) => r.path }, { label: "experiment", key: "experiment" }, { label: "description", key: "description" },
      { label: "size", key: "bytes", fmt: (v) => (v / 1024).toFixed(1) + " kB" }])}</div>`;
  panel.querySelectorAll("tbody tr").forEach((tr, i) => {
    const td = tr.querySelector("td");
    td.innerHTML = `<a href="${esc(new URL(files[i].path, DATA).href)}" download>${esc(files[i].path.split("/").pop())}</a>`;
  });
}

const RENDER = { overview: renderOverview, lab: renderLab, research: renderResearch, fairvalue: renderFairValue,
  demand: renderDemand, math: renderMath, data: renderData, downloads: renderDownloads };

const host = document.getElementById("mpf-app");
if (host) mount(host);
