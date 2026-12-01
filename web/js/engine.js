// @ts-check
/**
 * The particle-filter engine in JavaScript: a line-by-line port of src/marketpf/core (weights, the four resampling
 * schemes, the bootstrap filter with adaptive resampling) and of the univariate models and Kalman filters the
 * terminal's laboratory uses.  Random draws happen in exactly the same order as in Python, so with the same
 * CounterRNG seed the browser reproduces the Python engine (checked by web/tests.html against parity.json).
 */
import { CounterRNG } from "./rng.js?v=20261201a";

const LOG2PI = Math.log(2 * Math.PI);

// ------------------------------------------------------------------------------------------------ special functions
/** log Gamma by Lanczos (g=7, n=9), accurate to ~1e-15 for x > 0 */
export function lgamma(x) {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** standard normal CDF (erfc-based, |error| < 1.2e-7 is not good enough for parity, so use a high-precision erfc) */
export function normCdf(z) {
  return 0.5 * erfc(-z / Math.SQRT2);
}

/** complementary error function: W. J. Cody (1969) rational Chebyshev approximations, relative error ~1e-16 */
export function erfc(x) {
  const y = Math.abs(x);
  const expTail = (yy, r) => {             // exp(-yy^2) * r, split to keep precision (Cody's trick)
    const ysq = Math.trunc(yy * 16) / 16, del = (yy - ysq) * (yy + ysq);
    return Math.exp(-ysq * ysq) * Math.exp(-del) * r;
  };
  let res;
  if (y <= 0.46875) {
    const a = [3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02, 3.20937758913846947e03, 1.85777706184603153e-1];
    const b = [2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03, 2.84423683343917062e03];
    const ysq = y > 1.11e-16 ? y * y : 0;
    let xnum = a[4] * ysq, xden = ysq;
    for (let i = 0; i < 3; i++) { xnum = (xnum + a[i]) * ysq; xden = (xden + b[i]) * ysq; }
    return 1 - x * (xnum + a[3]) / (xden + b[3]);
  } else if (y <= 4) {
    const c = [5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01, 2.98635138197400131e02,
      8.81952221241769090e02, 1.71204761263407058e03, 2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8];
    const d = [1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02, 1.62138957456669019e03,
      3.29079923573345963e03, 4.36261909014324716e03, 3.43936767414372164e03, 1.23033935480374942e03];
    let xnum = c[8] * y, xden = y;
    for (let i = 0; i < 7; i++) { xnum = (xnum + c[i]) * y; xden = (xden + d[i]) * y; }
    res = expTail(y, (xnum + c[7]) / (xden + d[7]));
  } else {
    const p = [3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1, 1.60837851487422766e-2,
      6.58749161529837803e-4, 1.63153871373020978e-2];
    const q = [2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1, 6.05183413124413191e-2,
      2.33520497626869185e-3];
    const ysq = 1 / (y * y);
    let xnum = p[5] * ysq, xden = ysq;
    for (let i = 0; i < 4; i++) { xnum = (xnum + p[i]) * ysq; xden = (xden + q[i]) * ysq; }
    let r = ysq * (xnum + p[4]) / (xden + q[4]);
    r = (0.56418958354775628695 - r) / y;
    res = expTail(y, r);
  }
  return x < 0 ? 2 - res : res;
}

// ------------------------------------------------------------------------------------------------ observation noise
/**
 * log p(resid) for the noise families of models/densities.py
 * @param {string} family @param {number} resid @param {number} scale @param {number} nu @param {number} eps @param {number} k
 */
export function logpdf(family, resid, scale, nu = 5, eps = 0.05, k = 10) {
  const z = resid / scale;
  if (family === "gaussian") return -0.5 * z * z - Math.log(scale) - 0.5 * LOG2PI;
  if (family === "student_t") {
    const c = lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI);
    return c - Math.log(scale) - 0.5 * (nu + 1) * Math.log1p(z * z / nu);
  }
  if (family === "laplace") return -Math.abs(z) - Math.log(2 * scale);
  if (family === "mixture") {
    const a = Math.log1p(-eps) - 0.5 * z * z - Math.log(scale) - 0.5 * LOG2PI;
    const b = Math.log(eps) - 0.5 * (z / k) ** 2 - Math.log(scale * k) - 0.5 * LOG2PI;
    const m = Math.max(a, b);
    return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
  }
  throw new Error("unknown family " + family);
}

export function noiseVariance(family, scale, nu = 5, eps = 0.05, k = 10) {
  if (family === "gaussian") return scale * scale;
  if (family === "student_t") return nu > 2 ? scale * scale * nu / (nu - 2) : Infinity;
  if (family === "laplace") return 2 * scale * scale;
  if (family === "mixture") return scale * scale * ((1 - eps) + eps * k * k);
  throw new Error(family);
}

// ------------------------------------------------------------------------------------------------ weights & resampling
/** ESS = 1 / sum W^2 */
export function ess(W) {
  let s = 0;
  for (let i = 0; i < W.length; i++) s += W[i] * W[i];
  return 1 / s;
}

/** A_n = min{ i : C_i > su_n } for sorted su; C_last is set to 1 + 1e-12 exactly as in resampling.py */
export function inverseCdf(su, W) {
  const N = W.length, M = su.length;
  const cdf = new Float64Array(N);
  let s = 0;
  for (let i = 0; i < N; i++) { s += W[i]; cdf[i] = s; }
  cdf[N - 1] = 1 + 1e-12;
  const A = new Int32Array(M);
  let j = 0;
  for (let n = 0; n < M; n++) {
    while (j < N - 1 && su[n] >= cdf[j]) j++;
    A[n] = j;
  }
  return A;
}

export const RESAMPLERS = {
  multinomial(W, rng, M = W.length) {
    const u = rng.random(M + 1);
    const z = new Float64Array(M + 1);
    let s = 0;
    for (let i = 0; i <= M; i++) { s += -Math.log1p(-u[i]); z[i] = s; }
    const su = new Float64Array(M);
    for (let i = 0; i < M; i++) su[i] = z[i] / z[M];
    return inverseCdf(su, W);
  },
  stratified(W, rng, M = W.length) {
    const u = rng.random(M);
    const su = new Float64Array(M);
    for (let i = 0; i < M; i++) su[i] = (i + u[i]) / M;
    return inverseCdf(su, W);
  },
  systematic(W, rng, M = W.length) {
    const u = rng.random(1)[0];
    const su = new Float64Array(M);
    for (let i = 0; i < M; i++) su[i] = (i + u) / M;
    return inverseCdf(su, W);
  },
  residual(W, rng, M = W.length) {
    const N = W.length;
    const counts = new Int32Array(N);
    let tot = 0;
    const res = new Float64Array(N);
    for (let i = 0; i < N; i++) { const mw = M * W[i]; counts[i] = Math.floor(mw); tot += counts[i]; res[i] = mw - counts[i]; }
    const R = M - tot;
    const out = [];
    for (let i = 0; i < N; i++) for (let c = 0; c < counts[i]; c++) out.push(i);
    if (R > 0) {
      let rs = 0;
      for (let i = 0; i < N; i++) rs += res[i];
      for (let i = 0; i < N; i++) res[i] /= rs;
      const extra = RESAMPLERS.multinomial(res, rng, R);
      for (let i = 0; i < R; i++) out.push(extra[i]);
    }
    out.sort((a, b) => a - b);
    return Int32Array.from(out);
  },
};

/** weighted quantiles with the midpoint rule of bootstrap.weighted_quantiles */
export function weightedQuantiles(x, W, qs) {
  const n = x.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b] || a - b);
  const xs = new Float64Array(n), cw = new Float64Array(n);
  let c = 0;
  for (let i = 0; i < n; i++) { const w = W[idx[i]]; xs[i] = x[idx[i]]; c += w; cw[i] = c - 0.5 * w; }
  return qs.map((q) => {
    if (q <= cw[0]) return xs[0];
    if (q >= cw[n - 1]) return xs[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cw[mid] <= q) lo = mid; else hi = mid; }
    return xs[lo] + (xs[hi] - xs[lo]) * (q - cw[lo]) / (cw[hi] - cw[lo]);
  });
}

// ------------------------------------------------------------------------------------------------ models
/** Each model: dim, names, sampleInitial(N, rng), sampleTransition(t, X, rng), loglik(t, X, y), sim(T, rng). */
export class LocalLevel {
  constructor({ sx = 1, sy = 1, m0 = 0, s0 = 1, drift = 0, family = "gaussian", nu = 4, eps = 0.05, k = 10 } = {}) {
    Object.assign(this, { sx, sy, m0, s0, drift, family, nu, eps, k });
    this.dim = 1; this.names = ["level"];
  }
  sampleInitial(N, rng) { const z = rng.standardNormal(N); const X = new Float64Array(N); for (let i = 0; i < N; i++) X[i] = this.m0 + this.s0 * z[i]; return X; }
  sampleTransition(t, X, rng) { const z = rng.standardNormal(X.length); const Y = new Float64Array(X.length); for (let i = 0; i < X.length; i++) Y[i] = X[i] + this.drift + this.sx * z[i]; return Y; }
  loglik(t, X, y) {
    const out = new Float64Array(X.length);
    if (y === null || Number.isNaN(y)) return out;
    for (let i = 0; i < X.length; i++) out[i] = logpdf(this.family, y - X[i], this.sy, this.nu, this.eps, this.k);
    return out;
  }
  kalman() {
    return { F: 1, Q: this.sx * this.sx, H: 1, R: noiseVariance(this.family, this.sy, this.nu, this.eps, this.k), d: this.drift, c: 0, m0: this.m0, P0: this.s0 * this.s0 };
  }
}

export class StochasticVolatility {
  constructor({ mu = -9, phi = 0.97, sigma = 0.2, nu = null } = {}) {
    Object.assign(this, { mu, phi, sigma, nu });
    this.dim = 1; this.names = ["log variance"];
    this.sd0 = sigma / Math.sqrt(1 - phi * phi);
    if (nu) this.tc = lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI);
  }
  sampleInitial(N, rng) { const z = rng.standardNormal(N); const X = new Float64Array(N); for (let i = 0; i < N; i++) X[i] = this.mu + this.sd0 * z[i]; return X; }
  sampleTransition(t, X, rng) { const z = rng.standardNormal(X.length); const Y = new Float64Array(X.length); for (let i = 0; i < X.length; i++) Y[i] = this.mu + this.phi * (X[i] - this.mu) + this.sigma * z[i]; return Y; }
  loglik(t, X, y) {
    const out = new Float64Array(X.length);
    if (y === null || Number.isNaN(y)) return out;
    if (!this.nu) { for (let i = 0; i < X.length; i++) out[i] = -0.5 * (LOG2PI + X[i] + y * y * Math.exp(-X[i])); return out; }
    const nu = this.nu, f = Math.sqrt((nu - 2) / nu);
    for (let i = 0; i < X.length; i++) { const s = Math.exp(0.5 * X[i]) * f; const z = y / s; out[i] = this.tc - Math.log(s) - 0.5 * (nu + 1) * Math.log1p(z * z / nu); }
    return out;
  }
}

export class JumpDiffusion {
  constructor({ mu = 0, sigma = 0.01, p = 0.02, mJ = 0, sJ = 0.1, obsScale = 0.01, family = "gaussian", nu = 5, m0 = 0, s0 = 0.1 } = {}) {
    Object.assign(this, { mu, sigma, p, mJ, sJ, obsScale, family, nu, m0, s0 });
    this.dim = 2; this.names = ["level", "jump"];
  }
  sampleInitial(N, rng) { const z = rng.standardNormal(N); const X = new Float64Array(2 * N); for (let i = 0; i < N; i++) X[2 * i] = this.m0 + this.s0 * z[i]; return X; }
  sampleTransition(t, X, rng) {
    const N = X.length / 2, z = rng.standardNormal(N), u = rng.random(N), zj = rng.standardNormal(N);
    const Y = new Float64Array(2 * N);
    for (let i = 0; i < N; i++) { const b = u[i] < this.p ? 1 : 0; Y[2 * i] = X[2 * i] + this.mu + this.sigma * z[i] + b * (this.mJ + this.sJ * zj[i]); Y[2 * i + 1] = b; }
    return Y;
  }
  loglik(t, X, y) {
    const N = X.length / 2, out = new Float64Array(N);
    if (y === null || Number.isNaN(y)) return out;
    for (let i = 0; i < N; i++) out[i] = logpdf(this.family, y - X[2 * i], this.obsScale, this.nu);
    return out;
  }
  kalman() {
    const mean = this.mu + this.p * this.mJ, v = this.sigma ** 2 + this.p * (this.sJ ** 2 + this.mJ ** 2) - (this.p * this.mJ) ** 2;
    return { F: 1, Q: v, H: 1, R: noiseVariance(this.family, this.obsScale, this.nu), d: mean, c: 0, m0: this.m0, P0: this.s0 ** 2 };
  }
}

export class UNGM {
  constructor({ a = 0.5, b = 25, c = 8, sx = Math.sqrt(10), sy = 1, s0 = Math.sqrt(5) } = {}) {
    Object.assign(this, { a, b, c, sx, sy, s0 }); this.dim = 1; this.names = ["x"];
  }
  drift(t, x) { return this.a * x + this.b * x / (1 + x * x) + this.c * Math.cos(1.2 * t); }
  sampleInitial(N, rng) { const z = rng.standardNormal(N); const X = new Float64Array(N); for (let i = 0; i < N; i++) X[i] = this.s0 * z[i]; return X; }
  sampleTransition(t, X, rng) { const z = rng.standardNormal(X.length); const Y = new Float64Array(X.length); for (let i = 0; i < X.length; i++) Y[i] = this.drift(t, X[i]) + this.sx * z[i]; return Y; }
  loglik(t, X, y) {
    const out = new Float64Array(X.length);
    if (y === null || Number.isNaN(y)) return out;
    for (let i = 0; i < X.length; i++) { const r = (y - X[i] * X[i] / 20) / this.sy; out[i] = -0.5 * r * r - Math.log(this.sy) - 0.5 * LOG2PI; }
    return out;
  }
}

/** One latent level, two channels (columns) that may disagree: the 'contradictory observations' laboratory. */
export class TwoChannel {
  constructor({ sx = 0.05, m0 = 0, s0 = 0.2, scaleA = 0.05, scaleB = 0.05, family = "gaussian", nu = 4 } = {}) {
    Object.assign(this, { sx, m0, s0, scaleA, scaleB, family, nu }); this.dim = 1; this.names = ["level"];
  }
  sampleInitial(N, rng) { const z = rng.standardNormal(N); const X = new Float64Array(N); for (let i = 0; i < N; i++) X[i] = this.m0 + z[i] * this.s0; return X; }
  sampleTransition(t, X, rng) { const z = rng.standardNormal(X.length); const Y = new Float64Array(X.length); for (let i = 0; i < X.length; i++) Y[i] = X[i] + z[i] * this.sx; return Y; }
  loglik(t, X, y) {
    const out = new Float64Array(X.length);
    if (!y) return out;
    const [a, b] = y;
    for (let i = 0; i < X.length; i++) {
      let l = 0;
      if (!Number.isNaN(a)) l += logpdf(this.family, a - X[i], this.scaleA, this.nu);
      if (!Number.isNaN(b)) l += logpdf(this.family, b - X[i], this.scaleB, this.nu);
      out[i] = l;
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------------ bootstrap filter
/**
 * Bootstrap particle filter, same algorithm and draw order as core/bootstrap.py.
 * @param {any} model @param {any[]} y @param {{N?:number, scheme?:string, tau?:number, seed?:number, rng?:any,
 *   keep?:boolean, quantiles?:number[], stream?:number}} opts
 */
export function bootstrapFilter(model, y, opts = {}) {
  const N = opts.N ?? 1000, scheme = opts.scheme ?? "systematic", tau = opts.tau ?? 0.5;
  const rng = opts.rng ?? new CounterRNG(opts.seed ?? 0, opts.stream ?? 0);
  const qs = opts.quantiles ?? [0.05, 0.5, 0.95];
  const T = y.length, d = model.dim, keep = !!opts.keep;
  const out = {
    T, N, d, loglikInc: new Float64Array(T), ess: new Float64Array(T), resampled: new Uint8Array(T),
    nUnique: new Int32Array(T).fill(N), maxW: new Float64Array(T), mean: new Float64Array(T * d), sd: new Float64Array(T * d),
    q: qs.map(() => new Float64Array(T * d)), qs, snaps: keep ? [] : null, loglik: 0,
  };
  let logW = new Float64Array(N).fill(-Math.log(N));
  let X = null;
  for (let t = 0; t < T; t++) {
    let A = null;
    if (t === 0) {
      X = model.sampleInitial(N, rng);
    } else {
      const Wp = new Float64Array(N);
      for (let i = 0; i < N; i++) Wp[i] = Math.exp(logW[i]);
      const e = ess(Wp);
      if (tau >= 1 || e < tau * N) {
        A = RESAMPLERS[scheme](Wp, rng);
        const Xr = new Float64Array(N * d);
        for (let i = 0; i < N; i++) for (let j = 0; j < d; j++) Xr[i * d + j] = X[A[i] * d + j];
        X = Xr;
        logW.fill(-Math.log(N));
        out.resampled[t] = 1;
        out.nUnique[t] = new Set(A).size;
      }
      X = model.sampleTransition(t, X, rng);
    }
    const inc = model.loglik(t, X, y[t]);
    let m = -Infinity;
    const lw = new Float64Array(N);
    for (let i = 0; i < N; i++) { const v = Number.isNaN(inc[i]) ? -Infinity : inc[i]; lw[i] = logW[i] + v; if (lw[i] > m) m = lw[i]; }
    if (!Number.isFinite(m)) throw new Error(`all particles have zero likelihood at t=${t}`);
    let s = 0;
    const w = new Float64Array(N);
    for (let i = 0; i < N; i++) { w[i] = Math.exp(lw[i] - m); s += w[i]; }
    const li = m + Math.log(s);
    out.loglikInc[t] = li; out.loglik += li;
    const W = new Float64Array(N);
    let ss = 0, mx = 0;
    for (let i = 0; i < N; i++) { W[i] = w[i] / s; logW[i] = lw[i] - li; ss += W[i] * W[i]; if (W[i] > mx) mx = W[i]; }
    out.ess[t] = 1 / ss; out.maxW[t] = mx;
    for (let j = 0; j < d; j++) {
      let mu = 0;
      for (let i = 0; i < N; i++) mu += W[i] * X[i * d + j];
      let v = 0;
      for (let i = 0; i < N; i++) v += W[i] * (X[i * d + j] - mu) ** 2;
      out.mean[t * d + j] = mu; out.sd[t * d + j] = Math.sqrt(v);
      const col = d === 1 ? X : Float64Array.from({ length: N }, (_, i) => X[i * d + j]);
      const qv = weightedQuantiles(col, W, qs);
      qv.forEach((val, k) => { out.q[k][t * d + j] = val; });
    }
    if (keep) out.snaps.push({ X: X.slice(), W, A, resampled: !!out.resampled[t] });
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ Kalman filters
/** scalar Kalman filter (Joseph form) with NaN = missing; y may hold arrays of several observations of one state */
export function kalman1d(y, { F, Q, H, R, d = 0, c = 0, m0, P0 }) {
  const T = y.length, mean = new Float64Array(T), sd = new Float64Array(T), inc = new Float64Array(T);
  let m = m0, P = P0, ll = 0;
  for (let t = 0; t < T; t++) {
    if (t > 0) { m = F * m + d; P = F * P * F + Q; }
    const obs = Array.isArray(y[t]) ? y[t] : [y[t]];
    const Rs = Array.isArray(R) ? R : [R];
    for (let k = 0; k < obs.length; k++) {
      const yk = obs[k];
      if (yk === null || Number.isNaN(yk)) continue;
      const v = yk - (H * m + c), S = H * P * H + Rs[k], K = P * H / S;
      m = m + K * v;
      P = (1 - K * H) * P * (1 - K * H) + K * Rs[k] * K;
      const l = -0.5 * (LOG2PI + Math.log(S) + v * v / S);
      inc[t] += l; ll += l;
    }
    mean[t] = m; sd[t] = Math.sqrt(P);
  }
  return { mean, sd, loglikInc: inc, loglik: ll };
}

/** EKF and UKF for the UNGM (scalar), as in core/kalman.py */
export function ekfUNGM(y, mdl) {
  const T = y.length, mean = new Float64Array(T), sd = new Float64Array(T);
  let m = 0, P = mdl.s0 ** 2;
  for (let t = 0; t < T; t++) {
    if (t > 0) { const F = mdl.a + mdl.b * (1 - m * m) / (1 + m * m) ** 2; m = mdl.drift(t, m); P = F * P * F + mdl.sx ** 2; }
    const H = m / 10, yhat = m * m / 20, S = H * P * H + mdl.sy ** 2, K = P * H / S;
    if (!Number.isNaN(y[t])) { m = m + K * (y[t] - yhat); P = P - K * S * K; }
    mean[t] = m; sd[t] = Math.sqrt(Math.max(P, 1e-12));
  }
  return { mean, sd };
}

export function ukfUNGM(y, mdl, alpha = 1, beta = 2, kappa = 0) {
  const T = y.length, mean = new Float64Array(T), sd = new Float64Array(T);
  const n = 1, lam = alpha * alpha * (n + kappa) - n;
  const Wm = [lam / (n + lam), 1 / (2 * (n + lam)), 1 / (2 * (n + lam))];
  const Wc = [Wm[0] + 1 - alpha * alpha + beta, Wm[1], Wm[2]];
  let m = 0, P = mdl.s0 ** 2;
  const pts = (m, P) => { const s = Math.sqrt((n + lam) * P); return [m, m + s, m - s]; };
  for (let t = 0; t < T; t++) {
    if (t > 0) {
      const p = pts(m, P), f = p.map((x) => mdl.drift(t, x));
      m = Wm[0] * f[0] + Wm[1] * f[1] + Wm[2] * f[2];
      P = Wc[0] * (f[0] - m) ** 2 + Wc[1] * (f[1] - m) ** 2 + Wc[2] * (f[2] - m) ** 2 + mdl.sx ** 2;
    }
    const p = pts(m, P), h = p.map((x) => x * x / 20);
    const yh = Wm[0] * h[0] + Wm[1] * h[1] + Wm[2] * h[2];
    let S = mdl.sy ** 2, C = 0;
    for (let k = 0; k < 3; k++) { S += Wc[k] * (h[k] - yh) ** 2; C += Wc[k] * (p[k] - m) * (h[k] - yh); }
    if (!Number.isNaN(y[t])) { const K = C / S; m = m + K * (y[t] - yh); P = P - K * S * K; }
    mean[t] = m; sd[t] = Math.sqrt(Math.max(P, 1e-12));
  }
  return { mean, sd };
}

// ------------------------------------------------------------------------------------------------ simulation helpers
/** simulate (truth, observations) for the laboratory with its own stream so filtering draws stay comparable */
export function simulate(model, T, seed, obsFn) {
  const rng = new CounterRNG(seed, 7);
  let X = model.sampleInitial(1, rng);
  const xs = [], ys = [];
  for (let t = 0; t < T; t++) {
    if (t > 0) X = model.sampleTransition(t, X, rng);
    xs.push(Array.from(X));
    ys.push(obsFn(t, X, rng));
  }
  return { x: xs, y: ys };
}

/** genealogy: ancestors (index into each step's particle array) of the final particles, from stored snapshots */
export function lineages(snaps, maxLines = 60) {
  const T = snaps.length, N = snaps[T - 1].W.length;
  // trace every particle back (O(N T)) to count distinct ancestors; keep a subset of whole paths for drawing
  let cur = Int32Array.from({ length: N }, (_, i) => i);
  const uniq = new Array(T);
  uniq[T - 1] = N;
  const step = Math.max(1, Math.floor(N / maxLines));
  const keep = [];
  for (let i0 = 0; i0 < N; i0 += step) keep.push(i0);
  const lines = keep.map(() => new Array(T));
  keep.forEach((i0, k) => { lines[k][T - 1] = i0; });
  for (let t = T - 1; t > 0; t--) {
    const A = snaps[t].A;
    if (A) cur = Int32Array.from(cur, (i) => A[i]);
    uniq[t - 1] = new Set(cur).size;
    keep.forEach((i0, k) => { lines[k][t - 1] = cur[i0]; });
  }
  return { lines, uniq, N };
}
