"""9차 품종·작형 전환: 목표 달에 거래될 품종이 지금은 거래되지 않는 날의 예측.

    python scripts/research/r9/trans9.py --work out/r9 --r8 out/r8 --period dev|head    # trans9.parquet, <기간>_trans.csv, <기간>_trans_service.csv

t9  = 8차 전환 모델 t8과 그 품종의 평년 같은 달(N)의 로그 평균. (개발 기간에서 t8, N, 지난 철, 전년비 이전을 견줘 정함)
r9t = 사과·배 대표 줄의 예측. 전환 줄이면 (r9 + t9) / 2, 아니면 r9 그대로. 서비스 표본(모든 기준일)에서 견준다.
목표 달의 품종은 정답을 보지 않고 정한다: 지난해 같은 달 대표 줄의 값과 가장 가까운(2% 안) 품종.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from score7 import block_ci, block_p
from score9 import PERIOD, add_t9, ape, primary
from trans8 import GROUP, monthly

KS = {1: "m1", 3: "m3", 6: "m6"}
FRUIT = ("apple_rep", "pear_rep")  # r9t를 쓰는 줄. 개발 기간에서 배추·무는 옮기면 나빠졌다


def parts(t: pd.DataFrame) -> pd.DataFrame:
    """품종 줄마다: 지난 철, 평년, 전년비 이전, t8, t9."""
    t = t.dropna(subset=["y", "t8", "N"])
    out = []
    for (key, k), g in t.groupby(["key", "k"]):
        if g.goal.nunique() < 4:
            continue
        e = {c: ape(g[c], g.y) for c in ("L", "N", "full", "t8", "t9")}
        best = min(("L", "N", "full", "t8"), key=lambda c: e[c].mean())
        lo, hi = block_ci(g.goal.to_numpy(), e["t9"] - e[best])
        out.append({"key": key, "k": k, "blocks": g.goal.nunique(), "n": len(g), **{c: v.mean() for c, v in e.items()}, "best_r8": best, "gain_pct": (1 - e["t9"].mean() / e[best].mean()) * 100, "ci_low": lo, "ci_high": hi,
                    "p": block_p(g.goal.to_numpy(), e["t9"] - e[best])})
    return pd.DataFrame(out)


def service(e: pd.DataFrame, t: pd.DataFrame, series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """대표 줄의 모든 기준일을 전환 날과 같은 품종 날로 나눠 채점하고, 정답을 품종 안의 움직임과 구성 변화로 가른다."""
    keep = []
    for rep, members in GROUP.items():
        r = monthly(series[series.key == rep].set_index("date").x)
        m = {v: monthly(series[series.key == v].set_index("date").x) for v in members if (series.key == v).sum() >= 60}
        for k, target in KS.items():
            g = e[(e.key == rep) & (e.target == target)].copy()
            if g.empty:
                continue
            goal = pd.PeriodIndex(g.date, freq="M") + k
            ly = r.reindex(goal - 12).to_numpy()
            gap = np.column_stack([np.abs(x.reindex(goal - 12).to_numpy() - ly) for x in m.values()])
            low = np.nanmin(np.where(np.isfinite(gap), gap, 9), axis=1)
            g["variety"] = np.where(low < 0.02, np.array(list(m))[np.argmin(np.where(np.isfinite(gap), gap, 9), axis=1)], "")
            q = t[(t.rep == rep) & (t.k == k)][["key", "date", "t9", "t8"]].rename(columns={"key": "variety"})
            keep.append(g.assign(goal=goal.astype(str), k=k).merge(q, on=["variety", "date"], how="left"))
    d = pd.concat(keep, ignore_index=True)
    d["switch"] = d.t9.notna()
    d["r9t"] = np.where(d.switch & d.key.isin(FRUIT), (d.r9 + d.t9 - d.now) / 2, d.r9)
    d = d.dropna(subset=["y", "r9", "g8"])
    out = []
    for (key, k), g in d.groupby(["key", "k"]):
        for name, q in (("전체(서비스)", g), ("전환", g[g.switch]), ("같은 품종", g[~g.switch])):
            if q.goal.nunique() < 5:
                continue
            a, b, c = ape(q.g8, q.y), ape(q.r9, q.y), ape(q.r9t, q.y)
            lo, hi = block_ci(q.goal.to_numpy(), c - a)
            out.append({"key": key, "k": k, "sample": name, "n": len(q), "blocks": q.goal.nunique(), "g8": a.mean(), "r9": b.mean(), "r9t": c.mean(), "gain_vs_g8_pct": (1 - c.mean() / a.mean()) * 100, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out), d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    ap.add_argument("--targets", nargs="*", default=list(KS.values()))
    a = ap.parse_args()
    lo, hi = PERIOD[a.period]
    t = add_t9(pd.read_parquet(a.r8 / "trans8.parquet"))
    t = t[(t.goal >= lo) & (t.goal <= hi)]
    parts_ = [pd.read_parquet(a.work / f"experts9/{x}.parquet") for x in a.targets]
    e = pd.concat([g.assign(r9=primary(g)) for g in parts_])[["key", "date", "target", "now", "y", "r9"]]
    e = e.merge(pd.read_parquet(a.r8 / "pred8.parquet", columns=["key", "date", "target", "g8"]), on=["key", "date", "target"], how="left")
    e = e[e.key.isin(GROUP)]
    p = parts(t)
    s, d = service(e, t, pd.read_parquet(a.r8 / "series8.parquet"))
    ok = (d.goal >= lo) & (d.goal <= hi)
    s, _ = service(e[(e.date >= "2016-06-01")].merge(d[ok][["key", "date", "target"]], on=["key", "date", "target"]), t, pd.read_parquet(a.r8 / "series8.parquet"))
    p.round(3).to_csv(a.work / f"{a.period}_trans.csv", index=False)
    s.round(3).to_csv(a.work / f"{a.period}_trans_service.csv", index=False)
    d[ok].to_parquet(a.work / f"{a.period}_trans9.parquet")
    print(p.round(1).to_string(), s.round(1).to_string(), sep="\n")
