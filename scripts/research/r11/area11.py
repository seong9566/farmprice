"""재배면적 결정 예측(양파·마늘, 해마다 한 번, 심기 전 가을): 지난해 가격 반응 식 대 전년 그대로·5년 평균·추세.

    python scripts/research/r11/area11.py --lo 2005 --hi 2021 --out area_dev
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D


def data(item: str) -> pd.DataFrame:
    k = D.production(item)
    k = k.assign(y=k.PRD_DE.astype(str).str[:4].astype(int), v=pd.to_numeric(k.DT, errors="coerce"))
    a = np.log(k[k.ITM_NM.str.contains("면적")].groupby("y").v.max())
    q = pd.read_csv(D.W / f"raw/ppi/{item}.csv")
    m = q.month.astype(str).str.replace("-", "")
    p = pd.Series(np.log(q["index"].to_numpy(float)), pd.PeriodIndex(m.str[:4] + "-" + m.str[4:6], freq="M"))
    # 심는 때(9~11월)까지 본 값: 앞 12달(전년 10월~그해 9월) 평균의, 그 앞 5년 대비. 정답은 이듬해 거두는 면적
    rows = []
    for y in a.index[a.index >= 1986]:
        e = pd.Period(f"{y - 1}-09", "M")
        rows.append({"y": y, "a": a[y], "l": a.get(y - 1), "m5": np.log(np.exp(a.loc[y - 5:y - 1]).mean()), "p": p[e - 11:e].mean() - p[e - 71:e - 12].mean(), "p2": p[e - 23:e - 12].mean() - p[e - 83:e - 24].mean(), "da1": a.get(y - 1, np.nan) - a.get(y - 2, np.nan)})
    return pd.DataFrame(rows).dropna(subset=["l", "p"]).set_index("y")


def walk(d: pd.DataFrame, lo: int) -> pd.DataFrame:
    out = []
    for y in d.index[d.index >= lo]:
        t, x = d[(d.index < y)].dropna(), d.loc[[y]].fillna(0)
        f = lambda c, al=0.3: float(x[c].to_numpy()[0] @ np.linalg.solve(t[c].T @ t[c] + al * np.eye(len(c)), t[c].T @ (t.a - t.l)))
        out.append({"y": y, "actual": d.a[y], "last": d.l[y], "mean5": d.m5[y], "trend": d.l[y] + 0.5 * np.nan_to_num(d.da1[y]), "price": d.l[y] + f(["p"]), "memory": d.l[y] + f(["p", "p2", "da1"])})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=int, default=2005)
    ap.add_argument("--hi", type=int, default=2021)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = []
    for i in ("onion", "garlic"):
        w = walk(data(i)[lambda d: d.index <= a.hi], a.lo)
        w.assign(item=i).to_csv(D.W / f"r11/{a.out}_{i}.csv", index=False)
        e = {c: (np.abs(np.expm1(w[c] - w.actual)) * 100).mean() for c in ("last", "mean5", "trend", "price", "memory")}
        b = min(("last", "mean5", "trend"), key=e.get)
        r.append({"item": i, "years": len(w), "best_ref": b, **e, "gain_price_pct": (1 - e["price"] / e[b]) * 100, "gain_memory_pct": (1 - e["memory"] / e[b]) * 100, "dir_hit": (np.sign(w.price - w["last"]) == np.sign(w.actual - w["last"])).mean() * 100})
    r = pd.DataFrame(r)
    r.to_csv(D.W / f"r11/{a.out}.csv", index=False)
    print(r.round(2).to_string())
