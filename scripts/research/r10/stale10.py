"""10차: 자료가 며칠 묵었을 때의 정확도와, 30일을 넘는 거리를 30일 값으로 대신하던 9차 방식과의 비교.

    python scripts/research/r10/stale10.py --w <작업 폴더> --period dev|head     # <기간>10_stale.csv

발행일 = 관측일 + gap. 목표는 언제나 **발행일**에서 7·30일 뒤다. interp10: 관측일에서 h+gap일 뒤를 d1~d45 예측 사이를 이어 구한다. cap9: 30일이 넘으면 d30 값을 그대로 쓴다(9차 실전 방식).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r7")]
from model10 import EXPERTS
from score7 import block_ci

DAYS = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "d37": 37, "d45": 45}
GAPS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15)


def path(p: np.ndarray, h: float, cap: float | None = None) -> np.ndarray:
    """p: 줄 × 일곱 거리의 로그 변화. 관측일에서 h일 뒤의 예상."""
    xs = np.array([0, *DAYS.values()], float)
    h = min(h, cap) if cap else h
    j = int(np.searchsorted(xs, h, side="left"))
    full = np.column_stack([np.zeros(len(p)), p])
    if xs[j] == h:
        return full[:, j]
    w = (h - xs[j - 1]) / (xs[j] - xs[j - 1])
    return full[:, j - 1] * (1 - w) + full[:, j] * w


def after(x: pd.Series, when: pd.DatetimeIndex, wait: int = 3) -> np.ndarray:
    i = x.index.searchsorted(when)
    ok = i < len(x)
    j = np.minimum(i, len(x) - 1)
    ok &= (x.index[j] - when).days <= wait
    return np.where(ok, x.to_numpy()[j], np.nan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    a = ap.parse_args()
    parts = []
    for t in DAYS:
        d = pd.read_parquet(a.w / f"r10/walk/{t}.parquet", columns=["key", "date", "now", "cat", *EXPERTS])
        parts.append(d.assign(target=t, p=d[list(EXPERTS)].mean(axis=1).where(d.lgb.notna())))
    p = pd.concat(parts).pivot(index=["key", "date"], columns="target", values="p")[list(DAYS)].dropna()
    now = parts[0].set_index(["key", "date"]).now.reindex(p.index).to_numpy()
    s = pd.read_parquet(a.w / "base/series8.parquet", columns=["key", "date", "x"])
    x = {k: g.set_index("date").x.sort_index() for k, g in s.groupby("key")}
    lo, hi = ("2017-01-01", "2021-12-31") if a.period == "dev" else ("2022-01-01", "2026-11-30")
    key, date = p.index.get_level_values(0), pd.DatetimeIndex(p.index.get_level_values(1))
    rows = []
    for h in (7, 30):
        for g in GAPS:
            goal = date + pd.Timedelta(days=h + g)
            y = np.full(len(p), np.nan)
            for k in np.unique(key):
                i = np.where(key == k)[0]
                y[i] = after(x[k], goal[i])
            ok = np.isfinite(y) & (goal >= lo) & (goal <= hi)
            v = p.to_numpy()
            e = pd.DataFrame({"key": key[ok], "block": goal[ok].strftime("%Y-%m"), "interp10": np.abs(np.exp(now + path(v, h + g) - y) - 1)[ok] * 100, "cap9": np.abs(np.exp(now + path(v, h + g, 30) - y) - 1)[ok] * 100, "now": np.abs(np.exp(now - y) - 1)[ok] * 100})
            for k, q in e.groupby("key"):
                if q.block.nunique() >= 12:
                    c = block_ci(q.block.to_numpy(), (q.interp10 - q.cap9).to_numpy())
                    rows.append({"key": k, "horizon": f"D{h}", "gap_days": g, "n": len(q), "interp10": q.interp10.mean(), "cap9": q.cap9.mean(), "now": q["now"].mean(), "ci_low": c[0], "ci_high": c[1]})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(a.w / f"r10/{a.period}10_stale.csv", index=False)
    b = r[r.gap_days == 0].set_index(["key", "horizon"]).interp10
    r["rel"] = r.interp10 / b.reindex(pd.MultiIndex.from_frame(r[["key", "horizon"]])).to_numpy()
    print(r.groupby(["horizon", "gap_days"])[["interp10", "cap9", "now", "rel"]].mean().round(3).to_string())
