// 11차 가상 시장 계산식(onion11.py, pork11.py)을 화면에서 돌리기 위해 옮긴 것. 같은 난수를 넣으면 파이썬과 같은 값이 나온다(parity.mjs로 확인).
const clip = (x, a, b) => Math.min(b, Math.max(a, x));
const logit = (x) => { x = clip(x, 1e-4, 1 - 1e-4); return Math.log(x / (1 - x)); };
const sigm = (x) => 1 / (1 + Math.exp(-x));
const fill = (n, v) => new Float64Array(n).fill(v);

export function rng(seed) { // 화면용 난수(mulberry32 + Box-Muller)
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => { if (spare !== null) { const s = spare; spare = null; return s; } const r = Math.sqrt(-2 * Math.log(1 - u())), w = 2 * Math.PI * u(); spare = r * Math.sin(w); return r * Math.cos(w); };
}

const FRESH = { 4: 0.12, 5: 0.18, 6: 0.28, 7: 0.24, 8: 0.18 };
const LEAD = { 4: 0.35, 5: 0.7 };
const LOSS = { 9: 0.02, 10: 0.02, 11: 0.025, 12: 0.03, 1: 0.03, 2: 0.04, 3: 0.05, 4: 0.06, 5: 0.06 };
const lead = (m) => LEAD[m] ?? (m >= 6 ? 1 : 0);

function planned(cal, m) {
  const f = { 7: 0.01, ...cal, 4: 0.995, 5: 1 };
  if (m === 6) return [0, 0];
  const prev = m !== 7 ? (f[m > 1 ? m - 1 : 12] ?? 0) : 0;
  if (m === 4 || m === 5) return [0, Math.max(f[m] - prev, 0)];
  return [f[m], Math.max(f[m] - prev, 0)];
}

export function onion(s, p, H, paths, firms, z, k = {}) {
  const N = paths * firms, out = {};
  for (const n of ["price", "release", "imports", "stock", "fresh", "gov"]) out[n] = Array.from({ length: H }, () => fill(paths, 0));
  out.firms = [];
  const hold = fill(N, Math.max(0, s.stock * Math.exp(k.stock ?? 0)) / firms), cost = fill(N, 0), mem = fill(N, 0), share = fill(N, s.released), sell = fill(N, 0);
  for (let i = 0; i < N; i++) cost[i] = s.cost + p.spread * z();
  for (let i = 0; i < N; i++) mem[i] = s.last_margin + 0.5 * p.spread * z();
  const qNew = fill(paths, 0), qOld = fill(paths, s.q_old), u = fill(paths, 0), lp = fill(paths, s.price), last = fill(paths, s.price), intake = fill(paths, s.intake), arr = fill(paths, s.imp_dev);
  for (let i = 0; i < paths; i++) qNew[i] = s.q_new + (k.q_new ?? 0) + s.q_unc * z();
  const l0 = lead(s.month), q0 = s.month >= 4 && s.month <= 6 ? s.q_new : 0;
  u.fill(s.price - (s.normal[s.month - 1] + p.beta * ((1 - l0) * s.q_old + l0 * (s.month <= 6 ? q0 : s.q_old))));
  let m = s.month, book = 0;
  for (let t = 0; t < H; t++) {
    m = (m % 12) + 1;
    if (m === 7) {
      for (let i = 0; i < N; i++) mem[i] = 0.5 * mem[i] + 0.5 * (last[(i / firms) | 0] - cost[i]);
      for (let a = 0; a < paths; a++) { qOld[a] = qNew[a]; intake[a] = Math.min(s.norm_intake * Math.exp(qOld[a]), s.capacity || Infinity); }
      for (let i = 0; i < N; i++) { const a = (i / firms) | 0; hold[i] = intake[a] / firms; cost[i] = last[a] - 0.45 + p.spread * z(); share[i] = 0; }
      for (let a = 0; a < paths; a++) qNew[a] = p.area_e * (last[a] - s.normal[5]) + p.sig_yield * Math.SQRT2 * z();
    }
    const base = s.normal[m - 1] + (k.demand ?? 0) + (t < 12 ? k.demand_m?.[m] ?? 0 : 0), ld = lead(m), nImp = s.imports[m - 1], gov = t < 12 ? k.gov?.[m] ?? 0 : 0, push = t < ((18 - s.month) % 12) + (s.month >= 3 && s.month <= 6 ? 12 : 0) ? k.release ?? 0 : 0, [f0, f1] = planned(s.cal, m), nFresh = s.fresh * (FRESH[m] ?? 0), normC = f1 * s.norm_intake + nFresh + nImp;
    const keep = m !== 6 ? p.rho : p.rho * p.kappa;
    for (let a = 0; a < paths; a++) u[a] = keep * u[a] + p.sig_u * z();
    for (let a = 0; a < paths; a++) {
      const q = m <= 6 ? qNew[a] : qOld[a], mix = (1 - ld) * qOld[a] + ld * q, fresh = nFresh * Math.exp(q);
      const imp = nImp > 0 ? nImp * Math.exp(clip(0.6 * arr[a] + (k.imports ?? 0) - (k.cost_fx ?? 0), -3, 2)) : 0;
      const lo = a * firms, hi = lo + firms; let avg = 0, before = 0;
      for (let i = lo; i < hi; i++) { avg += share[i]; before += hold[i]; }
      avg /= firms;
      let guess = lp[a], rel = 0; const thin = p.g_stock * Math.log(Math.max(intake[a], 1) / s.norm_intake);
      for (let it = 0; it < 6; it++) {
        rel = 0;
        for (let i = lo; i < hi; i++) {
          if (f0 > 0) {
            const x = p.g_margin * clip(guess - cost[i], -1, 1) - p.g_loss * clip(mem[i], -1, 1) - thin - p.g_exp * clip(base - guess, -0.5, 0.5) + p.g_herd * (avg - share[i]) + push;
            sell[i] = clip((sigm(logit(f0) + x) - share[i]) / Math.max(1 - share[i], 1e-6), 0, 1) * hold[i];
          } else sell[i] = m === 4 || m === 5 ? hold[i] : 0;
          rel += sell[i];
        }
        const c = rel * 0.93 + fresh + imp + gov, tight = Math.log(Math.max(c, 0.25 * normC) / normC) - mix;
        guess = 0.5 * guess + 0.5 * (base + p.beta * mix + p.beta_m * clip(tight, -1.2, 1.2) + u[a]);
      }
      let after = 0, lost = 0;
      for (let i = lo; i < hi; i++) { if (hold[i] > 0) share[i] += ((1 - share[i]) * sell[i]) / Math.max(hold[i], 1e-9); hold[i] -= sell[i]; const r = hold[i] * (LOSS[m] ?? 0); lost += r; hold[i] -= r; after += hold[i]; }
      book = Math.max(book, Math.abs(before - after - rel - lost));
      last[a] = lp[a]; lp[a] = guess; arr[a] = 0.5 * arr[a] + p.imp_e * (guess - s.normal[m - 1]);
      out.price[t][a] = guess; out.release[t][a] = rel; out.imports[t][a] = imp; out.stock[t][a] = after; out.fresh[t][a] = fresh; out.gov[t][a] = gov;
    }
    out.firms.push(Array.from(hold.slice(0, firms)));
  }
  out.ledger_gap = book;
  return out;
}

const KG = 0.0565, FX_FADE = 6;
export function pork(s, p, H, paths, farms, z, k = {}) {
  const N = paths * farms, out = {};
  for (const n of ["price", "kill", "imports", "stock", "use"]) out[n] = Array.from({ length: H }, () => fill(paths, 0));
  out.firms = [];
  const trait = fill(N, 0), late = fill(N, 0);
  for (let i = 0; i < N; i++) trait[i] = 1 + 0.5 * z();
  const plan0 = Math.exp(s.coh[0]) * s.kill[0] * KG + Math.exp(s.pipe[0]) * s.imports[0], norm0 = s.kill[0] * KG + s.imports[0];
  const move0 = clip(0.25 * (s.stock - s.norm_stock * Math.exp(clip(-p.stk_e * (s.price - s.normal[0]) * 4, -1, 1))), -0.3 * plan0, s.stock);
  const u = fill(paths, s.price - s.normal[0] + p.flex * Math.log((plan0 + move0) / norm0)), stock = fill(paths, s.stock * Math.exp(k.stock ?? 0)), lp = fill(paths, s.price), prev = fill(paths, s.price), rel = fill(paths, s.rel), press = fill(paths, 0), ek = fill(paths, 0);
  const order = s.pipe.map((v) => fill(paths, v)); let book = 0;
  for (let t = 1; t <= H; t++) {
    for (let a = 0; a < paths; a++) ek[a] = z();
    for (let a = 0; a < paths; a++) u[a] = p.rho * u[a] + p.sig * z();
    const o = order.shift(), next = fill(paths, 0), cal = ((+s.month.slice(5) + t - 1) % 12) + 1, cut = (k.standstill?.[t] ?? 0) + (t <= 12 ? k.standstill_m?.[cal] ?? 0 : 0), normUse = s.kill[t] * KG + s.imports[t];
    const base = s.normal[t] + (k.demand ?? 0) + (t <= 12 ? k.demand_m?.[cal] ?? 0 : 0);
    for (let a = 0; a < paths; a++) {
      const can = Math.exp(s.coh[t] + (k.herd ?? 0) + (t >= 10 ? k.herd_path ?? 0 : 0) + p.sig_kill * ek[a]);
      const look = 0.6 * (s.normal[Math.min(t + 1, H)] - s.normal[t]) - (1 - p.rho) * (lp[a] - s.normal[t - 1]);
      let sum = 0, rsum = 0;
      for (let i = a * farms; i < (a + 1) * farms; i++) {
        const ready = can + late[i], want = -p.g_exp * trait[i] * look - p.g_mem * Math.min(s.margin, 0) + (k.ship ?? 0) + p.g_herd * press[a];
        const sell = ready * Math.exp(want > 0 ? clip(want, 0, 0.2) : clip(want, -0.29, 0)) * (1 - cut);
        late[i] = ready - sell; sum += sell; rsum += ready;
      }
      const kill = (sum / farms) * s.kill[t]; press[a] = 0.5 * press[a] + (sum - rsum) / farms;
      const arr = Math.exp(clip(o[a] + (t >= (k.imports_from ?? 1) ? k.imports ?? 0 : 0), -3, 2)) * s.imports[t], plan = kill * KG + arr;
      let guess = base + u[a], move = 0, use = 0;
      for (let it = 0; it < 20; it++) {
        const goal = s.norm_stock * Math.exp(clip(-p.stk_e * (guess - s.normal[t]) * 4, -1, 1));
        move = clip(0.25 * (stock[a] - goal), -0.3 * plan, stock[a]); use = plan + move;
        guess = 0.5 * guess + 0.5 * (base + u[a] - p.flex * Math.log(use / normUse));
      }
      const before = stock[a]; stock[a] -= move; book = Math.max(book, Math.abs(plan + before - stock[a] - use));
      prev[a] = lp[a]; lp[a] = guess; rel[a] = 0.7 * rel[a] + (lp[a] - prev[a]) - (t === 1 ? k.cost_fx ?? 0 : 0);
      next[a] = p.imp_e * rel[a] - 0.6 * (k.cost_fx ?? 0) * Math.max(0, 1 - (t - 1) / FX_FADE);
      out.price[t - 1][a] = guess; out.kill[t - 1][a] = kill; out.imports[t - 1][a] = arr; out.stock[t - 1][a] = stock[a]; out.use[t - 1][a] = use;
    }
    order.push(next); out.firms.push(Array.from(late.slice(0, farms)));
  }
  out.ledger_gap = book;
  return out;
}

export function quantile(a, q) { const b = Float64Array.from(a).sort(), i = (b.length - 1) * q, l = Math.floor(i); return b[l] + (b[Math.min(l + 1, b.length - 1)] - b[l]) * (i - l); }
