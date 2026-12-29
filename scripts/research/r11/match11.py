"""가상 시장과 실제 시장의 일치도, 수렴(에이전트 수·반복 수), 실행 시간과 메모리.

    python scripts/research/r11/match11.py --part match     # match11.csv
    python scripts/research/r11/match11.py --part scale     # scale11.csv
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import behav11 as H
import data11 as D
import onion11 as O
import onionfc11 as F
import pork11 as P


def _onion(os_):
    return F.run(os_, 7, paths=150, firms=15, rho=0.8, kappa=0.3)


def match() -> None:
    os_ = [o for o in F.origins("2014-01", "2026-10") if o.day == 22]
    with ProcessPoolExecutor(4) as ex:
        a = pd.concat(ex.map(_onion, [os_[i::4] for i in range(4)]))
    p = P.run(os_, 7, 200)
    d, rel = H.pork_base().copy(), D.release().dropna(subset=["frac"])
    d["use"] = d.kill * P.KG + d.imports - d.stock_dom.diff() - d.stock_imp.ffill().diff().fillna(0)
    rows = []

    def add(item, what, k, sim, act, naive, lo=None, hi=None, now=None):
        z = pd.DataFrame({"s": np.asarray(sim, float), "a": np.asarray(act, float), "n": np.asarray(naive, float)})
        z["lo"], z["hi"], z["now"] = (np.asarray(v, float) if v is not None else np.nan for v in (lo, hi, now))
        z = z.dropna(subset=["s", "a", "n"])
        r = {"item": item, "what": what, "k": k, "n": len(z), "mape_sim": (np.abs(np.expm1(z.s - z.a)) * 100).mean(), "mape_keep": (np.abs(np.expm1(z.now - z.a)) * 100).mean() if now is not None else np.nan, "mape_season": (np.abs(np.expm1(z.n - z.a)) * 100).mean(), "bias_pct": np.expm1((z.s - z.a).mean()) * 100, "corr_level": z.s.corr(z.a), "corr_anomaly": (z.s - z.n).corr(z.a - z.n)}
        if lo is not None:
            r |= {"in80_pct": ((z.a >= z.lo) & (z.a <= z.hi)).mean() * 100, "corr_change": (z.s - z.now).corr(z.a - z.now), "same_direction_pct": (np.sign(z.s - z.now) == np.sign(z.a - z.now)).mean() * 100, "sd_ratio": (z.s - z.now).std() / (z.a - z.now).std()}
        rows.append(r)

    mp = {"onion": F.month_price(), "pork": d.price}
    for item, q in (("onion", a), ("pork", p)):
        for k in (1, 3, 6):
            g = q[q.k == k]
            goal = [o.to_period("M") + k for o in g.origin]
            nrm = [H.norm(mp[item], x, o.to_period("M") - 1) for x, o in zip(goal, g.origin)]
            add(item, "가격", k, g.sim, mp[item].reindex(goal), nrm, g.lo, g.hi, g.now)
            if item == "pork":
                for n, w in (("kill", "도축"), ("imports", "수입량"), ("use", "겉보기 소비")):
                    y = np.log(d[n])
                    add(item, w, k, np.log(g[n]), y.reindex(goal), [H.norm(y, x, o.to_period("M") - 1) for x, o in zip(goal, g.origin)])
                y = np.log((d.stock_dom + d.stock_imp)["2018-04":])  # 가상 시장이 수입산까지 셈하는 때부터
                add(item, "재고", k, np.log(g.stock), y.reindex(goal), [H.norm(y, x, o.to_period("M") - 2) for x, o in zip(goal, g.origin)])
            else:
                act = {(r.crop_year, r.m): r.stock_kt for r in rel.itertuples()}
                want = [act.get((x.year if x.month >= 7 else x.year - 1, x.month), np.nan) if x.month in (9, 10, 11, 2) else np.nan for x in goal]
                m = np.isfinite(want)
                nn = [np.log(np.nanmean([act.get((x.year - j if x.month >= 7 else x.year - 1 - j, x.month), np.nan) for j in range(1, 6)])) if ok else np.nan for x, ok in zip(goal, m)]
                add(item, "저장업체 재고", k, np.log(g["stock"].clip(lower=1)), np.log(want), nn)
    t = pd.DataFrame(rows)
    t.to_csv(D.W / "r11/match11.csv", index=False)
    print(t.round(2).to_string())


def scale() -> None:
    rows = []
    o = pd.Timestamp("2026-10-22")
    so, po, sp, pp = F.state_at(o), F.params_at(o, rho=0.8, kappa=0.3), P.state_at(o), P.params_at(o)
    f = {"onion": lambda n, k, s: O.simulate(so, po, 12, paths=k, firms=n, seed=s), "pork": lambda n, k, s: P.simulate(sp, pp, 12, paths=k, farms=n, seed=s)}
    for item in f:
        ref = np.median(f[item](200, 4000, 99)["price"], axis=0)
        for n, k in ((1, 200), (5, 200), (20, 200), (100, 200), (500, 200), (20, 20), (20, 50), (20, 1000), (20, 4000)):
            t0 = time.time()
            q = [np.median(f[item](n, k, s)["price"], axis=0) for s in range(8)]
            dt = (time.time() - t0) / 8
            q = np.array(q)
            rows.append({"item": item, "agents": n, "paths": k, "seconds": dt, "array_mb": n * k * 8 * 5 / 1e6, "seed_sd_pct": q.std(axis=0).mean() * 100, "gap_to_ref_pct": np.abs(q.mean(axis=0) - ref).mean() * 100})
    t = pd.DataFrame(rows)
    t["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    t.to_csv(D.W / "r11/scale11.csv", index=False)
    print(t.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("match", "scale"), required=True)
    {"match": match, "scale": scale}[ap.parse_args().part]()
