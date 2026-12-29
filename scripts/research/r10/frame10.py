"""10차 특징 표: 실전에서 날마다 다시 만들 수 있는 재료(도매가·경락가·달력)만으로 만든다.

    python scripts/research/r10/frame10.py --base <series8.parquet가 있는 폴더> --kamis <kamis_wholesale_all> --out <폴더>    # frame10.parquet

9차 표와 다른 점
- 9차는 경매(서울), 월보, 물량, 시계열 AI, 기상을 특징에 넣었지만 실전 기준일에는 그 값이 대부분 비어 있었다(2026-12-24 줄의 81%에 경매 특징 없음,
  67%에 기상 없음, 과거 시험에서는 74~100% 있음). 과거 시험과 실전의 조건이 달라지므로 뺐다. 개발 기간에서는 넣지 않은 쪽의 오차가 더 작았다.
- 새 특징: 조사 도시들이 엇갈려 움직인 정도(먼저 바뀐 도시를 나머지가 따라가는지), 값이 멈춰 있던 날수, 계절 움직임이 해마다 달랐던 정도.
- 새 대상: 자료가 묵었을 때 쓸 d37, d45(관측일에서 37·45일 뒤).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8")]
import frame9 as F9
import series8 as S

F = F9.F
F.DAYS = {**F.DAYS, "d37": 37, "d45": 45}
F.TARGETS = (*F.DAYS, *F.AVGS, *F.MONS)
TARGETS = ("d1", "d3", "d7", "d14", "d30", "d37", "d45", "a7", "a30", "m0", "m1", "m2", "m3", "m6", "m12")
CITY = ["c_move1", "c_move3", "c_lead", "c_lead7", "still", "range90", "volr"]


def city_features(city: pd.DataFrame, x: pd.Series) -> pd.DataFrame:
    """도시별 가격(원/kg)에서: 최근에 움직인 도시의 몫, 먼저 움직인 도시와 나머지의 차이, 값이 멈춰 있던 날수."""
    p = np.log(city.reindex(x.index).ffill(limit=5))
    k = p.notna().sum(axis=1).clip(lower=1)
    out = pd.DataFrame(index=x.index)
    for n in (1, 3):
        ch = p - p.shift(n)
        out[f"c_move{n}"] = (ch.abs() > 1e-9).sum(axis=1) / k
    for n, name in ((3, "c_lead"), (7, "c_lead7")):
        ch = p - p.shift(n)
        moved = ch.where(ch.abs() > 1e-9)
        share = moved.notna().sum(axis=1) / k
        out[name] = (moved.median(axis=1) * (1 - share)).fillna(0.0)  # 움직인 도시들의 크기만큼 나머지가 아직 안 움직인 몫
    return out


def own_features(x: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=x.index)
    moved = x.diff().abs() > 1e-9
    last = pd.Series(np.where(moved, np.arange(len(x)), np.nan), x.index).ffill().fillna(0)
    out["still"] = (np.arange(len(x)) - last).clip(upper=40)
    hi, lo = x.rolling("90D", min_periods=20).max(), x.rolling("90D", min_periods=20).min()
    out["range90"] = ((x - lo) / (hi - lo).clip(lower=0.01)).clip(0, 1)
    step = x.diff()
    out["volr"] = np.log((step.abs().rolling(5, min_periods=3).mean() + 1e-3) / (step.abs().rolling(60, min_periods=20).mean() + 1e-3))
    return out


def spread_years(f: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """대상마다 지난 해들의 같은 시기 움직임이 해마다 얼마나 달랐나(US)와 바로 작년의 움직임(U1)."""
    out = {}
    for key, g in f.groupby("key", sort=False):
        x = series[series.key == key].set_index("date").x
        day, ma7, n = pd.DatetimeIndex(g.date), np.log(np.exp(x).rolling("7D").mean()), np.exp(x).groupby(x.index.to_period("M"))
        monthly = np.log(n.mean())[n.size() >= F.MIN_MONTH_DAYS]
        y1 = lambda k, shift=0, ma7=ma7, day=day: F.before(ma7, day - pd.Timedelta(days=365 * k - shift), 20)
        for t in F.TARGETS:
            if t in F.MONS:
                goal = day.to_period("M") + F.MONS[t]
                m = np.vstack([monthly.reindex(goal - 12 * k).to_numpy() - y1(k) if not (t == "m12" and k == 1) else np.full(len(g), np.nan) for k in range(1, 6)])
            else:
                h = F.DAYS.get(t) or F.MID[t]
                m = np.vstack([y1(k, h + 3) - y1(k) for k in range(1, 6)])
            ok = np.isfinite(m).sum(axis=0)
            with np.errstate(all="ignore"):
                sd = np.where(ok >= 3, np.nanstd(np.where(ok >= 3, m, np.nan), axis=0), np.nan)
            out.setdefault(f"US_{t}", []).append(pd.Series(sd, g.index))
            out.setdefault(f"U1_{t}", []).append(pd.Series(m[0], g.index))
    return pd.DataFrame({c: pd.concat(v) for c, v in out.items()}).reindex(f.index)


def cities(kamis: Path, series: pd.DataFrame) -> pd.DataFrame:
    d, parts, got = S.load(kamis), [], {}
    for key, (item, _, names, _, _) in S.S.items():
        got[key] = S.city_table(d, item, names, "상품" if key == "citrus_old" else S.TOP.get(item, "상품"))
    for key, x in ((k, g.set_index("date").x) for k, g in series.groupby("key", sort=False)):
        f = own_features(x)
        src = got.get(key)
        if src is None and key in S.REP:  # 대표 줄은 그날 조사된 작형의 도시별 평균
            tabs = [got[m] for m in S.REP[key][1]]
            src = pd.concat(tabs).groupby(level=0).mean()
        elif src is None and key in S.MONTH_RULE:
            rule, main = S.MONTH_RULE[key][1:]
            src = pd.concat([got[rule.get(m, main)][lambda t, m=m: t.index.month == m] for m in range(1, 13)]).sort_index()
        if src is not None:
            f = f.join(city_features(src, x))
        parts.append(f.assign(key=key).rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)


def build(series: pd.DataFrame, meta: pd.DataFrame, kamis: Path) -> pd.DataFrame:
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    F.weather = lambda _: pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    f = F.build(series, meta, None).reset_index(drop=True)
    f = F9.year_ahead(f, series)
    f = f.join(spread_years(f, series))
    return f.merge(cities(kamis, series), on=["key", "date"], how="left")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--kamis", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    f = build(pd.read_parquet(a.base / "series8.parquet"), pd.read_csv(a.base / "series_meta.csv"), a.kamis)
    f.to_parquet(a.out / "frame10.parquet")
    print(f.shape, f.date.max())
    print(f[f.date == f.date.max()].notna().mean()[lambda s: (s < 0.6) & ~s.index.str.startswith("y_")].round(2).to_string())
