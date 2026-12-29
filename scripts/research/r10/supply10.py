"""10차 수급 서술 표(사후, 예측 시험이 아님): 여섯 시장 정산 물량과 가격이 주마다 함께 어떻게 움직이나, 급등락 구간의 오차.

    python scripts/research/r10/supply10.py --w <작업 폴더>     # supply_price.csv, supply_steps.csv, spike_error10.csv

탄력성: 주별 전년 대비 변화의 변화(로그). 가격이 물량을 부르기도 하므로 '함께 움직인 정도'이지 원인의 크기가 아니다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from market10 import daily, read


def pairs(g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, steps = [], []
    for key, q in g.groupby("key"):
        s = q.assign(w=q.date.dt.to_period("W")).groupby(["w", "market"])[["kg", "amount"]].sum().unstack()
        kg, won = s["kg"], s["amount"]
        if "110001" not in kg or len(kg) < 150:
            continue
        every = kg.dropna(axis=1, thresh=int(len(kg) * 0.8)).columns
        a = kg[every].sum(axis=1, min_count=len(every))
        p = np.log(won[every].sum(axis=1, min_count=len(every)) / a)
        v, garak, rest = np.log(a), np.log(kg["110001"]), np.log(kg[every.drop("110001")].sum(axis=1, min_count=1))
        y = lambda x: x - x.shift(52)  # 전년 같은 주와의 차이로 계절을 없앤다
        dv, dp = y(v).diff().clip(-1, 1), y(p).diff().clip(-1, 1)
        d = pd.DataFrame({"dv": dv, "dp": dp, **{f"after{k}": (y(p).shift(-k) - y(p)).clip(-1.5, 1.5) for k in (1, 2, 4)}}).dropna()
        if len(d) < 100:
            continue
        z = pd.DataFrame({"g": y(garak).diff(), "r": y(rest).diff()}).dropna()
        rows.append({"key": key, "weeks": len(d), "price_per_volume": np.polyfit(d.dv, d.dp, 1)[0], "corr_same_week": d.dv.corr(d.dp), **{f"corr_after_{k}w": d.dv.corr(d[f"after{k}"]) for k in (1, 2, 4)},
                     "opposite_pct": (np.sign(d.dv) == np.sign(d.dp)).mean() * 100, "garak_rest_corr": z.g.corr(z.r), "garak_down_rest_up_pct": (z.r[z.g < -0.1] > 0).mean() * 100})
        b = pd.cut(d.dv, [-9, -0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 9], labels=["-33% 넘게 감소", "-18~-33%", "-10~-18%", "±10%", "+11~+22%", "+22~+49%", "+49% 넘게 증가"])
        steps.append(d.assign(b=b, key=key))
    t = pd.concat(steps)
    st = t.groupby("b", observed=True).agg(weeks=("dp", "size"), price_same_week=("dp", "median"), price_p90=("dp", lambda x: x.quantile(0.9)), price_after4=("after4", "median")).reset_index()
    for c in ("price_same_week", "price_p90", "price_after4"):
        st[c] = np.expm1(st[c]) * 100
    return pd.DataFrame(rows), st


def spikes(w: Path) -> pd.DataFrame:
    """급등락이 실제로 난 줄과 9차 오차 상위 10% 줄에서, 9차와 10차(c10·final 같은 줄)의 오차."""
    e = pd.read_parquet(w / "r10/pred10.parquet", columns=["key", "date", "target", "y", "c10"])
    r = pd.read_parquet(w / "r9/pred9.parquet", columns=["key", "date", "target", "r9"])
    cut = pd.read_csv(w / "r8/spike_cut.csv").set_index("key").cut
    e = e[e.key.isin(cut.index)].merge(r, on=["key", "date", "target"]).dropna()
    e = e[(e.date >= "2022-01-01")]
    rows = []
    for t in ("d7", "d30", "m1"):
        d = e[e.target == t]
        a10, a9, a0 = (np.abs(np.expm1(x - d.y)) * 100 for x in (d.c10, d.r9, 0.0))
        hot, big = d.y.abs() > d.key.map(cut), a9 >= a9.groupby(d.key).transform(lambda s: s.quantile(0.9))
        big10 = a10 >= a10.groupby(d.key).transform(lambda s: s.quantile(0.9))
        for name, i, j in (("급등락 구간", hot, hot), ("각자의 상위 10%", big, big10), ("그 밖", ~hot, ~hot), ("전체", hot | ~hot, hot | ~hot)):
            m = lambda a, k, d=d: a[k].groupby(d.key[k]).mean().mean()
            rows.append({"target": t, "group": name, "n": int(i.sum()), "now": m(a0, i), "r9": m(a9, i), "c10": m(a10, j)})
    x = pd.DataFrame(rows)
    x["vs_r9_pct"], x["vs_now_pct"] = (x.c10 / x.r9 - 1) * 100, (x.c10 / x.now - 1) * 100
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    w = ap.parse_args().w
    a, b = pairs(daily(read(w / "data/raw")))
    c = spikes(w)
    for n, t in (("supply_price", a), ("supply_steps", b), ("spike_error10", c)):
        t.round(4).to_csv(w / f"r10/{n}.csv", index=False)
        print(t.round(2).to_string())
    print(a.median(numeric_only=True).round(2))
