"""8차 H2: 목표 달의 품종(작형)이 지금은 거래되지 않을 때의 예측 t8.

    python scripts/research/r8/trans8.py --out out/r8      # trans8.parquet, trans_scores.csv

t8 = 목표 품종의 지난 철 같은 달 가격(L) + a + b1·(지금 거래되는 대표 줄의 전년 대비 수준 yoy) + b2·(L의 그 품종 평년 대비 편차).
계수는 풀 전체의 전환 줄(사과, 배, 배추, 무, 감귤, 포도, 방울토마토)에서 해마다 1월 1일에 그때까지 정답이 나온 줄로 다시 배운다(k마다 따로).
값은 로그 가격.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent.parent / "r7"))
from score7 import block_ci, block_p  # noqa: E402

GROUP = {"apple_rep": ("apple", "apple_hongro", "apple_tsugaru"), "pear_rep": ("pear", "pear_wonhwang"),
         "baechu": ("baechu_spring", "baechu_highland", "baechu_fall", "baechu_winter"), "radish": ("radish_spring", "radish_highland", "radish_fall", "radish_winter"),
         "citrus": ("citrus_noji", "citrus_siseol"), "grape": ("grape_campbell", "grape_geobong", "grape_shine", "grape_mba"), "cherry": ("cherry_old", "cherry_daechu")}
KS = (1, 3, 6)
IDLE = 7  # 목표 품종의 조사가 이 날수 넘게 없으면 '거래되지 않는 중'
HEAD, OTHER = ("2022-01", "2026-11"), ("2017-01", "2021-12")


def monthly(x: pd.Series) -> pd.Series:
    g = np.exp(x).groupby(x.index.to_period("M"))
    return np.log(g.mean())[g.size() >= 5]


def rows(frame: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    out = []
    last_month = series.date.max().to_period("M")
    for rep, members in GROUP.items():
        r = frame[frame.key == rep][["date", "now", "yoy"]].dropna(subset=["yoy"])
        month = pd.PeriodIndex(r.date, freq="M")
        for v in members:
            x = series[series.key == v].set_index("date").x
            if len(x) < 60:
                continue
            m = monthly(x)
            done = m[m.index < last_month]
            pos = x.index.searchsorted(r.date, side="right") - 1
            idle = np.where(pos >= 0, (r.date.to_numpy() - x.index.to_numpy()[np.maximum(pos, 0)]).astype("timedelta64[D]").astype(int), 999) > IDLE
            for k in KS:
                goal = month + k
                L = m.reindex(goal - 12).to_numpy()
                past = np.vstack([m.reindex(goal - 12 * j).to_numpy() for j in range(2, 6)])
                n = np.isfinite(past).sum(axis=0)
                with np.errstate(invalid="ignore"):
                    norm = np.where(n >= 2, np.nansum(past, axis=0) / np.maximum(n, 1), np.nan)
                t = pd.DataFrame({"rep": rep, "key": v, "date": r.date.to_numpy(), "k": k, "goal": goal.astype(str), "rep_now": r.now.to_numpy(), "L": L, "yoy": r.yoy.to_numpy(),
                                  "devL": L - norm, "N": np.where(n >= 2, (np.nansum(past, axis=0) + L) / (n + 1), np.nan), "y": done.reindex(goal).to_numpy(),
                                  "known": goal.to_timestamp(how="end").normalize().to_numpy()})
                out.append(t[idle & np.isfinite(L)])
    return pd.concat(out, ignore_index=True)


def fit(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["t8"] = np.nan
    x = lambda d: np.column_stack([d.yoy, d.devL.fillna(0), d.devL.isna()])  # noqa: E731
    for y in range(2015, 2028):
        for k in KS:
            tr = (t.known < pd.Timestamp(y, 1, 1)) & t.y.notna() & (t.k == k)
            te = (t.date.dt.year == y) & (t.k == k)
            if tr.sum() < 300 or te.sum() == 0:
                continue
            a = t[tr]
            m = Ridge(alpha=1.0).fit(x(a), (a.y - a.L).clip(*(a.y - a.L).quantile([0.01, 0.99])))
            t.loc[te, "t8"] = t.L[te] + m.predict(x(t[te]))
    t["full"] = t.L + t.yoy  # 전년 대비 수준을 그대로 옮긴 값
    return t


def score(t: pd.DataFrame) -> pd.DataFrame:
    ape = lambda p, y: np.abs(np.exp(p - y) - 1) * 100  # noqa: E731
    t = t.dropna(subset=["y", "t8", "N"])
    t = t.assign(period=np.select([(t.goal >= HEAD[0]) & (t.goal <= HEAD[1]), (t.goal >= OTHER[0]) & (t.goal <= OTHER[1])], ["head", "other"], ""))
    out = []
    for (key, k), g in t.groupby(["key", "k"]):
        h, o = g[g.period == "head"], g[g.period == "other"]
        if h.goal.nunique() < 4:
            continue
        e = {c: ape(h[c], h.y) for c in ("L", "N", "full", "t8")}
        best = min(("L", "N", "full"), key=lambda c: e[c].mean())
        lo, hi = block_ci(h.goal.to_numpy(), e["t8"] - e[best])
        out.append({"key": key, "k": k, "blocks": h.goal.nunique(), "n": len(h), "last_season": e["L"].mean(), "normal": e["N"].mean(), "yoy_full": e["full"].mean(), "t8": e["t8"].mean(),
                    "best_simple": best, "rel_gain_pct": (1 - e["t8"].mean() / e[best].mean()) * 100, "ci_low": lo, "ci_high": hi, "p": block_p(h.goal.to_numpy(), e["t8"] - e[best]),
                    "other_t8": ape(o.t8, o.y).mean() if len(o) else np.nan, "other_best": ape(o[best], o.y).mean() if len(o) else np.nan})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = fit(rows(pd.read_parquet(a.out / "frame8.parquet"), pd.read_parquet(a.out / "series8.parquet")))
    t.to_parquet(a.out / "trans8.parquet")
    s = score(t)
    s.round(3).to_csv(a.out / "trans_scores.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(s.round(2).to_string())
