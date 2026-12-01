// @ts-check
/** JavaScript-vs-Python parity checks: every number in data/parity.json must be reproduced by the browser engine. */
import { CounterRNG, philox4x32 } from "./rng.js?v=20261201a";
import * as E from "./engine.js?v=20261201a";

const MODELS = { LocalLevel: E.LocalLevel, StochasticVolatility: E.StochasticVolatility, UNGM: E.UNGM,
  JumpDiffusion: E.JumpDiffusion, TwoChannel: E.TwoChannel };

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    if (b[i] === null && (a[i] === null || Number.isNaN(a[i]))) continue;
    m = Math.max(m, Math.abs(a[i] - b[i]));
  }
  return m;
}

/** @param {any} P parity.json @returns {{name:string, ok:boolean, detail:string}[]} */
export function runParity(P) {
  const R = [];
  const check = (name, ok, detail) => R.push({ name, ok: !!ok, detail });
  for (const k of P.philox) {
    const o = philox4x32(k.ctr, k.key);
    check(`Philox4x32-10 known answer ${k.ctr.map((v) => v.toString(16)).join(" ")}`, o.every((v, i) => v === k.out[i]), o.map((v) => v.toString(16)).join(" "));
  }
  const r = new CounterRNG(P.rng.seed, P.rng.stream);
  const u7 = r.random(7), n5 = r.standardNormal(5), u1 = r.random(1);
  check("uniform stream (7 draws)", maxAbsDiff(u7, P.rng.random7) === 0, `max diff ${maxAbsDiff(u7, P.rng.random7)}`);
  check("normal stream (5 draws, Box-Muller)", maxAbsDiff(n5, P.rng.normal5) < 1e-14, `max diff ${maxAbsDiff(n5, P.rng.normal5).toExponential(2)}`);
  check("counter position after mixed draws", r.counter === P.rng.counter_after && maxAbsDiff(u1, P.rng.random1) === 0, `counter ${r.counter}`);
  for (const [sch, idx] of Object.entries(P.resampling.indices)) {
    const A = E.RESAMPLERS[sch](Float64Array.from(P.resampling.W), new CounterRNG(P.resampling.seed, P.resampling.stream));
    const same = A.length === idx.length && Array.from(A).every((v, i) => v === idx[i]);
    check(`${sch} resampling: identical ancestor indices`, same, `${A.length} indices`);
  }
  const q = E.weightedQuantiles(Float64Array.from(P.quantiles.x), Float64Array.from(P.quantiles.W), P.quantiles.qs);
  check("weighted quantiles", maxAbsDiff(q, P.quantiles.values) < 1e-12, `max diff ${maxAbsDiff(q, P.quantiles.values).toExponential(2)}`);
  let lp = 0;
  for (const c of P.logpdf) lp = Math.max(lp, Math.abs(E.logpdf(c.family, c.resid, c.scale, c.nu) - c.value));
  check("noise log-densities (4 families)", lp < 1e-12, `max diff ${lp.toExponential(2)}`);
  let lg = 0;
  for (const c of P.lgamma) lg = Math.max(lg, Math.abs(E.lgamma(c.x) - c.value));
  check("log-gamma (Lanczos)", lg < 1e-12, `max diff ${lg.toExponential(2)}`);
  let ef = 0;
  for (const c of P.erfc) ef = Math.max(ef, Math.abs(E.erfc(c.x) - c.value) / Math.max(c.value, 1e-300));
  check("erfc (Cody), relative", ef < 1e-13, `max rel diff ${ef.toExponential(2)}`);
  const y = P.kalman.y.map((v) => (v === null ? NaN : v));
  const k = E.kalman1d(y, P.kalman.args);
  check("Kalman filter log-likelihood", Math.abs(k.loglik - P.kalman.loglik) < 1e-10, `${k.loglik} vs ${P.kalman.loglik}`);
  check("Kalman filtered means and sds", Math.max(maxAbsDiff(k.mean, P.kalman.mean), maxAbsDiff(k.sd, P.kalman.sd)) < 1e-10,
    `max diff ${Math.max(maxAbsDiff(k.mean, P.kalman.mean), maxAbsDiff(k.sd, P.kalman.sd)).toExponential(2)}`);
  for (const c of P.pf) {
    const model = new MODELS[c.js_model](c.js_args);
    const yy = c.y.map((v) => (Array.isArray(v) ? v.map((w) => (w === null ? NaN : w)) : (v === null ? NaN : v)));
    const res = E.bootstrapFilter(model, yy, { N: c.N, scheme: c.scheme, tau: c.tau, seed: c.seed });
    const dl = Math.abs(res.loglik - c.loglik);
    const rs = Array.from(res.resampled).every((v, i) => v === c.resampled[i]);
    const dm = maxAbsDiff(res.mean, c.mean);
    check(`PF ${c.name}: same resampling steps`, rs, `${Array.from(res.resampled).reduce((a, b) => a + b, 0)} resampling events`);
    check(`PF ${c.name}: log-likelihood`, dl < 1e-8, `${res.loglik.toFixed(10)} vs ${c.loglik.toFixed(10)} (diff ${dl.toExponential(2)})`);
    check(`PF ${c.name}: filtered means`, dm < 1e-8, `max diff ${dm.toExponential(2)}`);
  }
  return R;
}
