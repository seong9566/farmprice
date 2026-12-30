"""TabPFN v2(표 자료용 사전학습 모델)로 옛 일곱 품목의 월 단위 기준일을 예측한다. GPU 없이 돈다. 해마다 1월 1일까지 정답이 확정된 줄만 배움 자료로 준다.

    <TabPFN 환경>/bin/python scripts/research/r12/tab12.py --table         # frame10에서 줄을 골라 r12/tab_rows.parquet
    <TabPFN 환경>/bin/python scripts/research/r12/tab12.py --run agri d30   # r12/tab_agri_d30.parquet
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from common12 import OUT

G = {"agri": ["onion", "clove", "apple", "pear", "bulb_daeseo", "bulb_hanji", "bulb_nanji", "onion_new", "apple_rep", "pear_rep"], "live": ["beef", "pork"]}
SCORE = ["onion", "clove", "apple", "pear", "bulb_daeseo", "bulb_hanji", "bulb_nanji", "beef", "pork"]
T = ("d7", "d14", "d30", "a30", "m1", "m3")
X = ["chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "vs_ma90", "vol30", "yoy", "norm_dev", "mid_gap", "seoul_gap", "heads_week", "heads_month", "mtd_gap", "sin1", "cos1", "sin2", "cos2", "to_festival", "from_festival", "range90", "volr", "cat_chg30", "all_chg30", "still"]


def rows() -> None:
    f = pd.read_parquet(OUT / "frame10.parquet")
    f = f[f.key.isin(G["agri"] + G["live"]) & (f.date >= "2010-01-01")]
    m, d = f.date.dt.to_period("M"), f.date.dt.day
    z = [f[c].assign(slot=s, month=m[c].astype(str)).sort_values("date").drop_duplicates(["key", "month"], keep="last") for s, c in {"d10": d <= 10, "d22": (d <= 22) & (d >= 12), "end": d >= 25}.items()]
    pd.concat(z, ignore_index=True).to_parquet(OUT / "tab_rows.parquet")


def run(g: str, t: str, live: bool = False) -> pd.DataFrame:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    f = pd.read_parquet(OUT / "tab_rows.parquet")
    if live:                                                                      # 실전 기준일(품목마다 마지막 거래일)이 22일도 말일도 아니면 그 줄을 더한다
        z = pd.read_parquet(OUT / "frame10.parquet").sort_values("date").drop_duplicates("key", keep="last")
        z = z[z.key.isin(G[g])].assign(slot="now", month=lambda v: v.date.dt.to_period("M").astype(str))
        f = pd.concat([f, z[~pd.MultiIndex.from_frame(z[["key", "date"]]).isin(pd.MultiIndex.from_frame(f[f.slot.isin(["d22", "end"])][["key", "date"]]))]], ignore_index=True)
    f = f[f.key.isin(G[g])].sort_values(["date", "key"]).reset_index(drop=True)
    use = [c for c in X if f[c].notna().mean() > 0.2]
    Z = f[use].copy()
    Z["U"], Z["N"], Z["L"], Z["k"] = f[f"U_{t}"], f[f"N_{t}"] - f.now, f[f"L_{t}"] - f.now, f.key.map({k: i for i, k in enumerate(G[g])})
    y, known, out = f[f"y_{t}"] - f.now, f[f"known_{t}"], []
    for yr in [int(f.date.max().year)] if live else range(2016 if g == "agri" else 2019, 2027):
        s = pd.Timestamp(yr, 1, 1)
        a = (y.notna() & (known < s)).to_numpy()
        b = ((f.date.dt.year == yr) & f.slot.isin(["now"] if live else ["d22", "end"]) & f.key.isin(SCORE)).to_numpy()
        if not b.any():
            continue
        size = (y[a].abs().groupby(f.key[a]).mean()).reindex(G[g]).fillna(y[a].abs().mean()).clip(lower=0.005)
        q = f.key.map(size).to_numpy()
        t0 = time.time()
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", n_estimators=4, random_state=12, ignore_pretraining_limits=True)
        m.fit(Z[a].to_numpy(float), (y[a] / q[a]).clip(-6, 6).to_numpy())
        p = m.predict(Z[b].to_numpy(float), output_type="median")
        out.append(f.loc[b, ["key", "date", "slot", "now"]].assign(target=t, y=y[b] + f.now[b], tab12=p * q[b] + f.now[b]))
        print(g, t, yr, int(a.sum()), int(b.sum()), round(time.time() - t0, 1), flush=True)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    if sys.argv[1] == "--table":
        rows()
    elif sys.argv[1] == "--live":
        pd.concat([run(sys.argv[2], t, True) for t in sys.argv[3:]]).to_parquet(OUT / f"tablive_{sys.argv[2]}.parquet")
    else:
        for t in sys.argv[3:]:
            run(sys.argv[2], t).to_parquet(OUT / f"tab_{sys.argv[2]}_{t}.parquet")
