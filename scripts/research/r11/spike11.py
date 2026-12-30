"""급등락: 10차 확률에 행동·시장 상태를 더하면 더 잡히나(양파, 돼지. 30일과 다음 달). 급등락은 품목별 문턱을 넘는 움직임(8차 정의 그대로).

    python scripts/research/r11/spike11.py --lo 2018-01 --hi 2021-12 --out spike_dev

경보: 배우는 줄에서 정밀도 65%를 지키며 재현율이 가장 큰 문턱. 못 지키면 확률 0.5.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import pork11 as P
import resid11 as R

FEAT = {"onion": R.B + R.C + R.T, "pork": ["kill_rec", "coh3", "coh6", "imp_rec", "stock_dev", "dev", "b_ship", "b_mem", "b_import"]}


def one(a):
    item, days = a
    return [{"date": d, **(R.features(d) if item == "onion" else P.features(d))} for d in days]


def table(item: str, target: str) -> pd.DataFrame:
    r = pd.read_parquet(D.W / f"r10/risk/{target}.parquet")
    r = r[r.key == item].sort_values("date")
    days = sorted(r.date.unique())[::3]  # 사흘마다: 겹치는 줄을 줄인다
    with ProcessPoolExecutor(4) as ex:
        f = pd.DataFrame([x for y in ex.map(one, [(item, days[i::4]) for i in range(4)]) for x in y])
    cut = pd.read_csv(D.W / "r10start/baseline/spike_cut.csv").set_index("key").cut[item]
    r = r.merge(f, on="date")
    r["up"], r["dn"] = (r.y > cut).astype(int), (r.y < -cut).astype(int)
    r["goal"] = (r.date.dt.to_period("M") + 1).astype(str) if target == "m1" else (r.date + pd.Timedelta(days=30)).dt.to_period("M").astype(str)
    return r[r.y.notna()]


def walk(r: pd.DataFrame, item: str) -> pd.DataFrame:
    cols = FEAT[item]
    lg = lambda p: np.log(p.clip(0.005, 0.995) / (1 - p.clip(0.005, 0.995)))
    out = []
    for s, pc in (("up", "p_up"), ("dn", "p_dn")):
        q = r.assign(side=s, hit=r[s], p10=r[pc], lp=lg(r[pc]), p11=np.nan, a10=0, a11=0)
        for y in sorted(q.date.dt.year.unique()):
            i, a = q.date.dt.year == y, q[q.known < pd.Timestamp(y, 1, 1)]
            if a.hit.sum() < 12 or a.lp.notna().sum() < 150:
                continue
            a = a[a.lp.notna()]
            mu, sd = a[cols].mean(), a[cols].std() + 1e-9
            x = lambda t: np.column_stack([t.lp.fillna(-3), ((t[cols] - mu) / sd).clip(-3, 3) * 0.3])
            m = LogisticRegression(alpha=1 / 0.3, max_iter=500).fit(x(a), a.hit)
            q.loc[i, "p11"] = m.predict_proba(x(q[i]))[:, 1]
            for c, tr in (("a10", a.p10), ("a11", pd.Series(m.predict_proba(x(a))[:, 1], a.index))):
                best, th = 0, 0.5
                for t in np.quantile(tr, np.linspace(0.7, 0.99, 30)):
                    z = tr >= t
                    if z.sum() >= 8 and a.hit[z].mean() >= 0.65 and a.hit[z].sum() > best:
                        best, th = a.hit[z].sum(), t
                q.loc[i, c] = (q.loc[i, "p10" if c == "a10" else "p11"] >= th).astype(int)
        out.append(q)
    return pd.concat(out)


def score(q: pd.DataFrame, lo, hi) -> pd.DataFrame:
    z = q[(q.goal >= lo) & (q.goal <= hi) & q.p11.notna() & q.p10.notna()]
    rows = []
    for (k, t, s), g in z.groupby(["key", "target", "side"], sort=False):
        n = g.hit.sum()
        f = lambda c, g=g: roc_auc_score(g.hit, g[c]) if 0 < g.hit.sum() < len(g) else np.nan
        pr = lambda c, g=g: (g.hit[g[c] == 1].mean() * 100 if g[c].sum() else np.nan, g.hit[g[c] == 1].sum() / max(g.hit.sum(), 1) * 100)
        rows.append({"item": k, "target": t, "side": s, "n": len(g), "events": int(n), "event_months": g[g.hit == 1].goal.nunique(), "auc10": f("p10"), "auc11": f("p11"), "precision10": pr("a10")[0], "recall10": pr("a10")[1], "precision11": pr("a11")[0], "recall11": pr("a11")[1]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", default="2018-01")
    ap.add_argument("--hi", default="2021-12")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    keep = D.W / "r11/spike_rows.parquet"
    if a.fresh or not keep.exists():  # 특징 식을 고치면 --fresh
        pd.concat([table(i, t).assign(target=t) for i in ("onion", "pork") for t in ("d30", "m1")]).to_parquet(keep)
    r = pd.read_parquet(keep)
    q = pd.concat([walk(g[(g.goal <= a.hi)], i) for (i, _), g in r.groupby(["key", "target"], sort=False)])
    q.to_parquet(D.W / f"r11/{a.out}_pred.parquet")
    s = score(q, a.lo, a.hi)
    s.to_csv(D.W / f"r11/{a.out}.csv", index=False)
    print(s.round(3).to_string())
