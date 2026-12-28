"""9차 예측 범위: r9의 80%·50% 범위와 포함률.

    python scripts/research/r9/range9.py --work out/r9 --period dev|head    # range9.parquet, <기간>_range.csv

해마다 1월 1일에, 그때까지 정답이 나온 r9의 표본 밖 오차(최근 4년)를 그날의 평소 움직임(최근 28일 변화율 크기와 줄 평균의 기하평균)으로 나눈 분위수로 범위를 만든다.
표본이 적은 줄은 부류의 분위수와 섞는다. 가운데 값은 r9 그대로다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from score9 import MEAN, MON, NAME, PERIOD, SIMPLE, SPAN, primary

QS = {"lo80": 0.1, "hi80": 0.9, "lo50": 0.25, "hi50": 0.75}
WIDE = 0.025  # 오차가 해마다 달라 개발 기간의 포함률이 75% 안팎이었다. 80% 범위의 양 끝을 이만큼 더 바깥 분위수로 잡는다
PULL = 60  # 줄의 분위수와 부류 분위수를 섞는 무게(조사일 수)


def bands(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["key", "date"]).reset_index(drop=True)
    usual = d.groupby("key").now.transform(lambda s: s.diff().abs().shift(1).rolling(250, min_periods=60).mean())
    recent = d.groupby("key").now.transform(lambda s: s.diff().abs().rolling(20, min_periods=8).mean())
    d["vol"] = (np.sqrt(((recent + 0.002) / (usual + 0.002)).clip(0.25, 4))).fillna(1.0)
    d["z"] = (d.y - d.r9) / d.vol
    for c in QS:
        d[c] = np.nan
    year = d.date.dt.year.to_numpy()
    for y in range(2017, 2027):
        past = d[d.z.notna() & (d.known < pd.Timestamp(y, 1, 1)) & (d.date >= pd.Timestamp(y - 4, 1, 1))]
        te = year == y
        if len(past) < 500 or not te.any():
            continue
        n = past.groupby("key").size().reindex(d.key[te]).fillna(0).to_numpy()
        for c, p in QS.items():
            q = p - WIDE if c == "lo80" else p + WIDE if c == "hi80" else p
            a = past.groupby("key").z.quantile(q).reindex(d.key[te]).to_numpy()
            b = past.groupby("cat").z.quantile(q).reindex(d["cat"][te]).fillna(past.z.quantile(q)).to_numpy()
            w = n / (n + PULL)
            d.loc[te, c] = d.r9[te] + (np.nan_to_num(a) * w + b * (1 - w)) * d.vol[te]
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    ap.add_argument("--targets", nargs="*", default=list(NAME))
    a = ap.parse_args()
    parts, rows = [], []
    lo, hi = PERIOD[a.period]
    for t in a.targets:
        e = pd.read_parquet(a.work / f"experts9/{t}.parquet", columns=["key", "cat", "date", "target", "y", "known", "now", *SIMPLE[1:], *MEAN])
        if a.period == "dev":
            e = e[e.date < "2022-01-01"]
        e["r9"] = primary(e)
        d = bands(e.drop(columns=[*MEAN, *SIMPLE[1:]]))
        parts.append(d)
        end = (d.date + pd.Timedelta(days=SPAN[t])).dt.to_period("M") if t in SPAN else d.date.dt.to_period("M") + MON[t]
        q = d[(end >= lo) & (end <= hi)].dropna(subset=["y", "lo80"])
        for key, g in q.groupby("key"):
            if len(g) >= 100:
                pin = sum(np.maximum(v * (g.y - g[c]), (v - 1) * (g.y - g[c])).mean() for c, v in QS.items()) / 4
                rows.append({"key": key, "target": NAME[t], "n": len(g), "cov80": ((g.y >= g.lo80) & (g.y <= g.hi80)).mean() * 100, "cov50": ((g.y >= g.lo50) & (g.y <= g.hi50)).mean() * 100,
                             "width80_pct": (np.exp(g.hi80) - np.exp(g.lo80)).mean() * 100, "pinball": pin * 100})
    r = pd.DataFrame(rows)
    r.round(3).to_csv(a.work / f"{a.period}_range.csv", index=False)
    if a.period == "head":
        pd.concat(parts, ignore_index=True).drop(columns=["z"]).to_parquet(a.work / "range9.parquet")
    r["ok"] = r.cov80.between(75, 85) * 100
    print(r.groupby("target")[["cov80", "cov50", "width80_pct", "ok"]].mean().round(1).to_string())
