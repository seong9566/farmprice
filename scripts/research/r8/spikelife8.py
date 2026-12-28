"""8차: 급등락 뒤 얼마나 가고 얼마나 돌아오는가(서술, 사후 분석).

    python scripts/research/r8/spikelife8.py --out out/r8      # spike_life.csv

급등락 = 7일 변화가 그 줄의 지난 5년 변화 절댓값의 95번째 백분위수를 넘은 날(같은 사건은 30일 안에 다시 세지 않음). 급변 전 가격 = 7일 전 가격.
30·60·90일 뒤(±7일 안의 첫 조사일) 가격이 급변 전 가격의 ±5% 안에 있거나 그것을 지나쳐 반대쪽에 있으면 '돌아옴'.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(out: Path) -> pd.DataFrame:
    s = pd.read_parquet(out / "series8.parquet")
    meta = pd.read_csv(out / "series_meta.csv").set_index("key").ko
    rows = []
    for key, g in s.groupby("key"):
        x = g.set_index("date").x.sort_index()
        day = x.index
        at = lambda d, x=x, day=day: (x.iloc[i] if (i := day.searchsorted(d)) < len(day) and day[i] <= d + pd.Timedelta(days=7) else np.nan)
        j = day.searchsorted(day - pd.Timedelta(days=7), side="right") - 1
        prev = pd.Series(np.where((j >= 0) & ((day - day[np.maximum(j, 0)]).days <= 14), x.to_numpy()[np.maximum(j, 0)], np.nan), day)
        chg = x - prev
        cut = chg.abs().rolling("1826D", min_periods=250).quantile(0.95).shift(1)
        last = {1: pd.Timestamp(0), -1: pd.Timestamp(0)}
        for d in day[(chg.abs() > cut) & (day >= "2017-01-01")]:
            side = int(np.sign(chg[d]))
            if d - last[side] < pd.Timedelta(days=30):
                continue
            last[side] = d
            r = {"key": key, "side": "up" if side > 0 else "dn", "size_pct": np.expm1(chg[d]) * 100}
            for h in (30, 60, 90):
                v = at(d + pd.Timedelta(days=h)) - prev[d]
                r[f"back{h}"] = np.nan if np.isnan(v) else float(side * v <= np.log(1.05))
            rows.append(r)
    e = pd.DataFrame(rows)
    t = e.groupby(["key", "side"]).agg(events=("size_pct", "size"), size_pct=("size_pct", "median"), **{f"back{h}_pct": (f"back{h}", lambda v: v.mean() * 100) for h in (30, 60, 90)}).reset_index()
    return t.assign(ko=t.key.map(meta)).round(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = run(a.out)
    t.to_csv(a.out / "spike_life.csv", index=False)
    print(t.to_string())
