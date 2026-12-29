"""9차 반입 물량 예측: 앞으로 7일(영업일 평균)과 다음 달(영업일 평균)의 가락 반입량을 걷는 창으로 맞히고 단순 규칙과 견준다.

    python scripts/research/r9/arrive9.py --work out/r9    # arrive9.parquet, arrive_scores.csv

자료는 2018년부터이고 채점은 두 해 뒤인 2020년부터다(결론은 탐색으로만 쓴다). 점수는 기준일 당일 물량까지 안다고 보고 낸 것이고, 가격 모델에는 이틀 전 값까지만 들어간다. 분기마다 그때까지 정답이 나온 줄로 다시 배운다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent.parent / "r8"))
sys.path.insert(0, str(Path(__file__).parent))
import frame8 as F
from supply9 import load, monthly

SIMPLE = ["recent", "last_year", "season"]


def ahead(x: pd.Series, n: int) -> np.ndarray:
    day = x.index
    c = np.r_[0, np.exp(x).cumsum().to_numpy()]
    lo, hi = day.searchsorted(day, side="right"), day.searchsorted(day + pd.Timedelta(days=n), side="right")
    ok = (day + pd.Timedelta(days=n) <= day[-1]) & (hi - lo >= 3)
    return np.where(ok, np.log(np.maximum(c[hi] - c[lo], 1) / np.maximum(hi - lo, 1)), np.nan)


def frame(d: pd.DataFrame, k: pd.DataFrame) -> pd.DataFrame:
    m = monthly(d).set_index(["key", "month"]).per_day
    out = []
    for key, g in d.groupby("key"):
        x = np.log(g.set_index("date").kg)
        day = x.index
        ma = {n: np.log(np.exp(x).rolling(f"{n}D").mean()) for n in (7, 14, 28)}
        ly = lambda s, sh=0, day=day: F.before(s, day - pd.Timedelta(days=364 - sh), 6)
        f = pd.DataFrame({"key": key, "date": day, "m7": ma[7], "m28": ma[28]}).reset_index(drop=True)
        p = np.log(np.exp(x) * 0 + (g.amount / g.kg).to_numpy()).clip(-5, 15)
        p7 = p.rolling("7D").mean()
        f["trend"] = (ma[7] - ma[28]).to_numpy()
        f["yoy"] = ma[28].to_numpy() - ly(ma[28])
        f["pyoy"] = p7.to_numpy() - ly(p7)
        f["pchg"] = p7.to_numpy() - F.before(p7, day - pd.Timedelta(days=28), 6)
        w = f.assign(target="w", y=ahead(x, 7), known=day + pd.Timedelta(days=7), last_year=ly(ma[7], 7), move=ly(ma[7], 7) - ly(ma[7]))
        month = day.to_period("M")
        mm = np.log(m[key]) if key in m.index.get_level_values(0) else pd.Series(dtype=float)
        mm = mm[mm.index < month[-1]] if len(mm) else mm
        n = f.assign(target="m1", y=mm.reindex(month + 1).to_numpy(), known=(month + 1).to_timestamp(how="end").normalize(), last_year=mm.reindex(month - 11).to_numpy(), move=mm.reindex(month - 11).to_numpy() - ly(ma[28]))
        out += [w, n]
    f = pd.concat(out, ignore_index=True)
    f["month"] = f.date.dt.to_period("M")
    q = k[k.k.isin([0, 1])].assign(f=lambda t: t.ship.fillna(t.area), pub=lambda t: pd.to_datetime(t["pub"]))[["item", "pub", "goal", "f"]].dropna().sort_values("pub")
    f["goal"] = np.where(f.target == "m1", (f.month + 1).astype(str), f.month.astype(str))
    f = pd.merge_asof(f.sort_values("date"), q.rename(columns={"item": "key"}), left_on="date", right_on="pub", by=["key", "goal"], allow_exact_matches=False)
    return f.rename(columns={"f": "outlook"}).drop(columns=["pub"]).sort_values(["target", "key", "date"]).reset_index(drop=True)


def model(f: pd.DataFrame, cols: list[str], first: pd.Timestamp) -> np.ndarray:
    out = np.full(len(f), np.nan)
    x = f[cols].copy()
    x["out_na"] = f.outlook.isna().astype(float)
    x = pd.concat([x, *[pd.Series(np.where(f.key == k, x[c].fillna(0), 0), name=f"{c}|{k}") for k in f.key.unique() for c in ("move", "yoy", "ly_gap")]], axis=1).fillna(0).clip(-1.5, 1.5)
    base = f.last_year.fillna(f.m7) if f.target.iat[0] == "m1" else f.m7  # 월 대상은 전년 같은 달에서, 주 대상은 최근 7일에서 얼마나 벗어나는지를 배운다
    y = f.y - base
    for q in pd.period_range(first, f.date.max(), freq="Q"):
        tr = (f.known < q.start_time) & y.notna()
        te = (f.date >= q.start_time) & (f.date <= q.end_time)
        if tr.sum() > 500 and te.any():
            out[te] = Ridge(alpha=20).fit(x[tr], y[tr].clip(-1.5, 1.5)).predict(x[te]) + base[te]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    d = load(a.work)
    k = pd.read_csv(a.work / "krei9.csv")
    f = frame(d, k)
    f["outlook"] = np.log1p(f.outlook.clip(-60, 100) / 100)
    f["out_gap"] = f.outlook - f.yoy  # 월보 전망과 지금 전년 대비의 차이
    f["ly_gap"] = f.last_year - f.m7
    f["recent"], f["season"] = f.m7, f.m7 + f.move
    first = (d.date.min() + pd.DateOffset(months=24)).normalize()
    parts = []
    for t, g in f.groupby("target"):
        g = g.reset_index(drop=True)
        base = ["ly_gap", "move", "trend", "yoy", "pyoy", "pchg"]
        g["model"], g["model_out"] = model(g, base, first), model(g, [*base, "outlook", "out_gap"], first)
        parts.append(g)
    f = pd.concat(parts)
    f.drop(columns="month").to_parquet(a.work / "arrive9.parquet")
    e = f.dropna(subset=["y", "model", *SIMPLE])
    ape = pd.DataFrame({c: (np.exp(e[c] - e.y) - 1).abs() * 100 for c in [*SIMPLE, "model", "model_out"]}).assign(key=e.key, target=e.target)
    s = ape.groupby(["target", "key"]).mean().reset_index()
    s["n"] = ape.groupby(["target", "key"]).size().to_numpy()
    s.round(2).to_csv(a.work / "arrive_scores.csv", index=False)
    print(first, s.round(1).to_string())
    print(s.groupby("target")[[*SIMPLE, "model", "model_out"]].mean().round(2))
