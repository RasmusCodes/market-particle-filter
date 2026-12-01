// @ts-check
/**
 * A small canvas chart library for the terminal: lines, bands, dots (particle clouds), bars and histograms on
 * linear, log or time axes, with a hover read-out.  Colours come from the .mpf CSS variables so light and dark
 * themes both work; charts redraw on resize and on theme change.
 */

/** @param {Element} el */
export function palette(el) {
  const cs = getComputedStyle(el);
  const v = (n, d) => (cs.getPropertyValue(n).trim() || d);
  return {
    ink: v("--mpf-ink", "#1a1a18"), muted: v("--mpf-muted", "#6b6963"), faint: v("--mpf-faint", "#8f8c84"),
    rule: v("--mpf-rule", "#e6e2d8"), surface: v("--mpf-surface", "#fff"), accent: v("--mpf-accent", "#14594b"),
    c: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--mpf-c${i}`, "#2a78d6")),
  };
}

const fmt = (v) => {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(3);
  return v.toFixed(4);
};
export const fmtNum = fmt;

/** log-axis labels: 10, 300, 3k, 0.03 */
const logFmt = (v) => (v >= 1000 ? `${Number((v / 1000).toPrecision(3))}k` : String(Number(v.toPrecision(3))));

/** tick labels with as many decimals as the tick spacing needs (25, 50 not 25.000) */
function tickFormatter(ticks) {
  if (ticks.length < 2) return fmt;
  const step = Math.abs(ticks[1] - ticks[0]);
  if (!(step > 0) || step >= 1e6 || step < 1e-4) return fmt;
  const dec = step >= 1 ? 0 : Math.min(6, Math.ceil(-Math.log10(step) - 1e-9));
  return (v) => (Math.abs(v) < step * 1e-9 ? "0" : v.toFixed(dec));
}

function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n + 0.5) || 10 * mag;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12 * span; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  return out;
}

function timeTicks(lo, hi) {
  const y0 = new Date(lo).getUTCFullYear(), y1 = new Date(hi).getUTCFullYear();
  const span = y1 - y0;
  const step = span > 30 ? 10 : span > 12 ? 4 : span > 6 ? 2 : 1;
  const out = [];
  for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) out.push(Date.UTC(y, 0, 1));
  if (out.length < 2) { out.length = 0; for (let m = 0; m < 12; m += 3) { const t = Date.UTC(y0, m, 1); if (t >= lo && t <= hi) out.push(t); } }
  return out;
}

export class Chart {
  /**
   * @param {HTMLElement} host
   * @param {{height?:number, x?:'linear'|'log'|'time', y?:'linear'|'log', xLabel?:string, yLabel?:string,
   *   legend?:boolean, hover?:boolean, yFmt?:(v:number)=>string, xFmt?:(v:number)=>string}} opts
   */
  constructor(host, opts = {}) {
    this.opts = { height: 240, x: "linear", y: "linear", legend: true, hover: true, ...opts };
    this.host = host;
    host.classList.add("mpf-chart");
    this.legendEl = document.createElement("div");
    this.legendEl.className = "mpf-legend";
    this.canvas = document.createElement("canvas");
    this.canvas.setAttribute("role", "img");
    this.tip = document.createElement("div");
    this.tip.className = "mpf-tip";
    this.tip.hidden = true;
    host.append(this.legendEl, this.canvas, this.tip);
    this.data = { lines: [], bands: [], dots: [], bars: [], vlines: [], hlines: [], stems: [] };
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(host);
    if (this.opts.hover) {
      this.canvas.addEventListener("mousemove", (e) => this.onHover(e));
      this.canvas.addEventListener("mouseleave", () => { this.tip.hidden = true; this.draw(); });
    }
  }

  set(data) {
    this.data = { lines: [], bands: [], dots: [], bars: [], vlines: [], hlines: [], stems: [], ...data };
    if (data.label) this.canvas.setAttribute("aria-label", data.label);
    this.renderLegend();
    this.draw();
    return this;
  }

  renderLegend() {
    if (!this.opts.legend) { this.legendEl.innerHTML = ""; return; }
    const items = [];
    for (const s of [...this.data.bands, ...this.data.lines, ...this.data.bars, ...this.data.dots, ...this.data.stems]) {
      if (s.label && !s.noLegend) items.push(`<span><i style="background:${s.color};${s.dash ? "opacity:.7" : ""}"></i>${s.label}</span>`);
    }
    this.legendEl.innerHTML = items.join("");
  }

  domain() {
    const xs = [], ys = [];
    const push = (x, y) => { if (Number.isFinite(x)) xs.push(x); if (Number.isFinite(y)) ys.push(y); };
    for (const s of this.data.lines) s.x.forEach((x, i) => push(x, s.y[i]));
    for (const s of this.data.bands) s.x.forEach((x, i) => { push(x, s.lo[i]); push(x, s.hi[i]); });
    for (const s of this.data.dots) for (let i = 0; i < s.x.length; i++) push(s.x[i], s.y[i]);
    for (const s of this.data.bars) s.x.forEach((x, i) => { push(x, s.y[i]); push(x, 0); if (s.width) { push(x - s.width / 2, NaN); push(x + s.width / 2, NaN); } });
    for (const s of this.data.stems) s.x.forEach((x, i) => { push(x, s.y[i]); push(x, 0); });
    const lg = (a) => a.filter((v) => v > 0);
    let x0 = Math.min(...(this.opts.x === "log" ? lg(xs) : xs)), x1 = Math.max(...(this.opts.x === "log" ? lg(xs) : xs));
    let y0 = Math.min(...(this.opts.y === "log" ? lg(ys) : ys)), y1 = Math.max(...(this.opts.y === "log" ? lg(ys) : ys));
    if (this.data.xDomain) [x0, x1] = this.data.xDomain;
    if (this.data.yDomain) [y0, y1] = this.data.yDomain;
    if (!Number.isFinite(x0)) { x0 = 0; x1 = 1; }
    if (!Number.isFinite(y0)) { y0 = 0; y1 = 1; }
    if (x1 === x0) { x1 = x0 + 1; }
    if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
    if (!this.data.yDomain && this.opts.y !== "log") { const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad; }
    return { x0, x1, y0, y1 };
  }

  draw() {
    const w = this.host.clientWidth || 600, h = this.opts.height;
    if (w <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
    this.canvas.style.height = h + "px";
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const P = palette(this.host);
    this.P = P;
    const m = { l: 52, r: 12, t: 8, b: 30 };
    const { x0, x1, y0, y1 } = this.domain();
    const tx = (x) => this.opts.x === "log" ? m.l + (Math.log(x) - Math.log(x0)) / (Math.log(x1) - Math.log(x0)) * (w - m.l - m.r)
      : m.l + (x - x0) / (x1 - x0) * (w - m.l - m.r);
    const ty = (y) => this.opts.y === "log" ? h - m.b - (Math.log(y) - Math.log(y0)) / (Math.log(y1) - Math.log(y0)) * (h - m.t - m.b)
      : h - m.b - (y - y0) / (y1 - y0) * (h - m.t - m.b);
    this.geom = { m, w, h, x0, x1, y0, y1, tx, ty };
    ctx.font = "11px system-ui, sans-serif";
    ctx.lineWidth = 1;
    // grid + axes
    const yt = this.opts.y === "log" ? logTicks(y0, y1) : niceTicks(y0, y1, 5);
    const yLab = this.opts.yFmt || (this.opts.y === "log" ? logFmt : tickFormatter(yt));
    ctx.strokeStyle = P.rule; ctx.fillStyle = P.muted; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const t of yt) {
      const yy = ty(t); if (yy < m.t - 1 || yy > h - m.b + 1) continue;
      ctx.beginPath(); ctx.moveTo(m.l, yy + 0.5); ctx.lineTo(w - m.r, yy + 0.5); ctx.stroke();
      ctx.fillText(yLab(t), m.l - 6, yy);
    }
    const xt = this.opts.x === "time" ? timeTicks(x0, x1) : this.opts.x === "log" ? logTicks(x0, x1) : niceTicks(x0, x1, 6);
    const xLab = this.opts.xFmt || (this.opts.x === "log" ? logFmt : tickFormatter(xt));
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const t of xt) {
      const xx = tx(t); if (xx < m.l - 1 || xx > w - m.r + 1) continue;
      ctx.fillText(this.opts.x === "time" ? String(new Date(t).getUTCFullYear()) : xLab(t), xx, h - m.b + 6);
    }
    ctx.strokeStyle = P.faint; ctx.beginPath(); ctx.moveTo(m.l, h - m.b + 0.5); ctx.lineTo(w - m.r, h - m.b + 0.5); ctx.stroke();
    if (this.opts.yLabel) { ctx.save(); ctx.translate(11, (m.t + h - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(this.opts.yLabel, 0, 0); ctx.restore(); }
    if (this.opts.xLabel) { ctx.textAlign = "right"; ctx.textBaseline = "bottom"; ctx.fillText(this.opts.xLabel, w - m.r, h - 1); }
    ctx.save();
    ctx.beginPath(); ctx.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b); ctx.clip();
    for (const b of this.data.bands) {
      ctx.fillStyle = b.color; ctx.globalAlpha = b.alpha ?? 0.18; ctx.beginPath();
      let started = false;
      for (let i = 0; i < b.x.length; i++) { if (!Number.isFinite(b.hi[i])) continue; const X = tx(b.x[i]), Y = ty(b.hi[i]); if (!started) { ctx.moveTo(X, Y); started = true; } else ctx.lineTo(X, Y); }
      for (let i = b.x.length - 1; i >= 0; i--) { if (!Number.isFinite(b.lo[i])) continue; ctx.lineTo(tx(b.x[i]), ty(b.lo[i])); }
      ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
    }
    for (const b of this.data.bars) {
      ctx.fillStyle = b.color; ctx.globalAlpha = b.alpha ?? 0.85;
      const bw = b.width ? Math.max(1, Math.abs(tx(b.x[0] + b.width) - tx(b.x[0])) - 1) : 6;
      for (let i = 0; i < b.x.length; i++) { const X = tx(b.x[i]), Y = ty(b.y[i]), Y0 = ty(Math.max(y0, 0)); ctx.fillRect(X - bw / 2, Math.min(Y, Y0), bw, Math.abs(Y0 - Y)); }
      ctx.globalAlpha = 1;
    }
    for (const d of this.data.dots) {
      ctx.fillStyle = d.color;
      const r = d.r ?? 1.6;
      for (let i = 0; i < d.x.length; i++) {
        const a = d.alpha ? d.alpha[i] : (d.a ?? 0.5);
        if (a <= 0.004) continue;
        ctx.globalAlpha = Math.min(1, a);
        if (d.shape === "x") { const X = tx(d.x[i]), Y = ty(d.y[i]); ctx.strokeStyle = d.color; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X - 3, Y - 3); ctx.lineTo(X + 3, Y + 3); ctx.moveTo(X - 3, Y + 3); ctx.lineTo(X + 3, Y - 3); ctx.stroke(); }
        else ctx.fillRect(tx(d.x[i]) - r, ty(d.y[i]) - r, 2 * r, 2 * r);
      }
      ctx.globalAlpha = 1;
    }
    for (const s of this.data.stems) {
      ctx.strokeStyle = s.color; ctx.lineWidth = 1;
      for (let i = 0; i < s.x.length; i++) { const X = tx(s.x[i]); ctx.beginPath(); ctx.moveTo(X, ty(0)); ctx.lineTo(X, ty(s.y[i])); ctx.stroke(); }
    }
    for (const l of this.data.lines) {
      ctx.strokeStyle = l.color; ctx.lineWidth = l.width ?? 1.6; ctx.setLineDash(l.dash ? [5, 4] : []);
      ctx.globalAlpha = l.alpha ?? 1;
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < l.x.length; i++) {
        const yv = l.y[i];
        if (!Number.isFinite(yv) || (this.opts.y === "log" && yv <= 0)) { pen = false; continue; }
        const X = tx(l.x[i]), Y = ty(yv);
        if (!pen) { ctx.moveTo(X, Y); pen = true; } else ctx.lineTo(X, Y);
      }
      ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      if (l.markers) { ctx.fillStyle = l.color; for (let i = 0; i < l.x.length; i++) if (Number.isFinite(l.y[i])) { ctx.beginPath(); ctx.arc(tx(l.x[i]), ty(l.y[i]), 2.6, 0, 2 * Math.PI); ctx.fill(); } }
    }
    for (const v of this.data.vlines) { ctx.strokeStyle = v.color || P.faint; ctx.lineWidth = v.width || 1; ctx.setLineDash(v.dash ? [3, 3] : []); const X = tx(v.x); ctx.beginPath(); ctx.moveTo(X, m.t); ctx.lineTo(X, h - m.b); ctx.stroke(); ctx.setLineDash([]); }
    for (const v of this.data.hlines) { ctx.strokeStyle = v.color || P.faint; ctx.setLineDash(v.dash ? [3, 3] : []); const Y = ty(v.y); ctx.beginPath(); ctx.moveTo(m.l, Y); ctx.lineTo(w - m.r, Y); ctx.stroke(); ctx.setLineDash([]); if (v.label) { ctx.fillStyle = v.color || P.muted; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(v.label, m.l + 4, Y - 2); } }
    if (this.hoverX !== undefined && this.hoverX !== null) { ctx.strokeStyle = P.faint; ctx.beginPath(); ctx.moveTo(this.hoverX, m.t); ctx.lineTo(this.hoverX, h - m.b); ctx.stroke(); }
    ctx.restore();
  }

  onHover(e) {
    if (!this.geom) return;
    const r = this.canvas.getBoundingClientRect();
    const px = e.clientX - r.left;
    const { m, w, x0, x1 } = this.geom;
    if (px < m.l || px > w - m.r) { this.tip.hidden = true; return; }
    const xv = this.opts.x === "log" ? Math.exp(Math.log(x0) + (px - m.l) / (w - m.l - m.r) * (Math.log(x1) - Math.log(x0)))
      : x0 + (px - m.l) / (w - m.l - m.r) * (x1 - x0);
    const rows = [];
    let snapX = null;
    const nearest = (xs) => { let bi = -1, bd = Infinity; for (let i = 0; i < xs.length; i++) { const d = Math.abs(xs[i] - xv); if (d < bd) { bd = d; bi = i; } } return bi; };
    for (const l of [...this.data.lines, ...this.data.bars, ...this.data.stems]) {
      if (!l.label || l.noTip) continue;
      const i = nearest(l.x); if (i < 0) continue;
      snapX = snapX ?? l.x[i];
      rows.push(`<div><span style="color:${l.color}">●</span> ${l.label}: <b>${(this.opts.yFmt || fmt)(l.y[i])}</b></div>`);
    }
    for (const b of this.data.bands) {
      if (!b.label || b.noTip) continue;
      const i = nearest(b.x); if (i < 0) continue;
      rows.push(`<div><span style="color:${b.color}">▮</span> ${b.label}: ${(this.opts.yFmt || fmt)(b.lo[i])} – ${(this.opts.yFmt || fmt)(b.hi[i])}</div>`);
    }
    if (!rows.length) { this.tip.hidden = true; return; }
    const head = this.opts.x === "time" ? new Date(snapX ?? xv).toISOString().slice(0, 10) : `${this.opts.xLabel || "x"} = ${(this.opts.xFmt || fmt)(snapX ?? xv)}`;
    this.tip.innerHTML = `<div class="mpf-muted">${head}</div>${rows.join("")}`;
    this.tip.hidden = false;
    const tw = this.tip.offsetWidth;
    this.tip.style.left = Math.min(Math.max(0, px + 12), this.host.clientWidth - tw - 4) + "px";
    this.tip.style.top = "26px";
    this.hoverX = this.geom.tx(snapX ?? xv);
    this.draw();
  }
}

function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const k of [1, 3]) { const v = k * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  }
  if (out.length < 2) {           // narrow log range: fall back to evenly spaced ticks
    return niceTicks(lo, hi, 4).filter((v) => v > 0);
  }
  return out;
}

/** weighted histogram helper: returns bin centres, widths, densities */
export function histogram(x, w, bins = 40, lo, hi) {
  const n = x.length;
  let a = lo ?? Infinity, b = hi ?? -Infinity;
  if (lo === undefined || hi === undefined) for (let i = 0; i < n; i++) { if (x[i] < a) a = x[i]; if (x[i] > b) b = x[i]; }
  if (!(b > a)) { a -= 0.5; b += 0.5; }
  const width = (b - a) / bins, dens = new Float64Array(bins);
  let tot = 0;
  for (let i = 0; i < n; i++) { const k = Math.min(bins - 1, Math.max(0, Math.floor((x[i] - a) / width))); const wi = w ? w[i] : 1; dens[k] += wi; tot += wi; }
  const centres = Array.from({ length: bins }, (_, k) => a + (k + 0.5) * width);
  return { x: centres, y: Array.from(dens, (d) => d / (tot * width)), width };
}

/** re-draw every chart when the site's theme flips (data-theme attribute or OS preference) */
export function watchTheme(charts) {
  const redraw = () => charts.forEach((c) => c.draw());
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", redraw);
}
