"""8차 채점 표의 뼈대: 줄 × 기준일마다 그날까지의 특징, 단순 기준의 재료, 대상별 정답을 한 표로 만든다.

    python scripts/research/r8/frame8.py --data-dir data --out out/r8      # frame8.parquet (약 2분)

값은 로그 가격이다. 특징은 기준일까지의 값만 쓴다(기상은 전날까지). 정답 열은 y_<대상>, 정답이 모두 공개되는 날은 known_<대상>.
대상: d1 d3 d7 d14 d30(그 날수 뒤, 사흘 안의 첫 조사일), a7 a30(앞으로 7·30일 평균), m0 m1 m3 m6(이번 달, +1, +3, +6달의 월평균).
대상마다 U_(지난 해들의 같은 시기 움직임), N_(평년 수준), L_(전년 수준)을 둔다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

DAYS = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30}
AVGS = {"a7": 7, "a30": 30}
MONS = {"m0": 0, "m1": 1, "m3": 3, "m6": 6}
TARGETS = (*DAYS, *AVGS, *MONS)
MID = {"a7": 4, "a30": 15}  # 평균 대상의 계절 움직임을 재는 가운데 날
MIN_MONTH_DAYS = 5
CLIM = ("2010-01-01", "2016-12-31")  # 기상 평년은 채점이 시작되기 전 해들로만 만든다


def before(s: pd.Series, when: pd.DatetimeIndex, wait: int) -> np.ndarray:
    """when 이전(포함) 가장 가까운 값. wait 일보다 오래된 값은 쓰지 않는다."""
    pos = s.index.searchsorted(when, side="right") - 1
    out = np.full(len(when), np.nan)
    ok = pos >= 0
    idx = np.where(ok)[0]
    near = (when[idx] - s.index[pos[idx]]).days <= wait
    out[idx[near]] = s.to_numpy()[pos[idx[near]]]
    return out


def after(s: pd.Series, when: pd.DatetimeIndex, wait: int = 3) -> np.ndarray:
    pos = s.index.searchsorted(when)
    out = np.full(len(when), np.nan)
    idx = np.where(pos < len(s))[0]
    near = (s.index[pos[idx]] - when[idx]).days <= wait
    out[idx[near]] = s.to_numpy()[pos[idx[near]]]
    return out


def past_years(fn, years: int = 5, least: int = 2) -> np.ndarray:
    """fn(k) = k해 전의 값 배열. 값이 있는 해가 least 이상이면 평균."""
    m = np.vstack([fn(k) for k in range(1, years + 1)])
    n = np.isfinite(m).sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.where(n >= least, np.nansum(m, axis=0) / np.maximum(n, 1), np.nan)


def festival_days(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """다음 설·추석까지 남은 날, 지난 설·추석에서 지난 날(60에서 자름)."""
    kr = holidays.country_holidays("KR", years=range(2009, 2030), language="ko")
    f = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d, n in kr.items() if n in ("설날", "추석")))
    nxt = f[np.minimum(f.searchsorted(index), len(f) - 1)]
    prv = f[np.maximum(f.searchsorted(index, side="right") - 1, 0)]
    return np.clip((nxt - index).days, 0, 60), np.clip((index - prv).days, 0, 60)


def weather(data_dir: Path) -> pd.DataFrame:
    """기존 수집 지점(양파·마늘 주산지 ASOS)의 평균으로 만든 전국 대용 기상. 날짜 d의 값은 d-1일까지의 관측만 쓴다."""
    rows = []
    for f in sorted((data_dir / "raw" / "asos").glob("*/*.jsonl")):
        with open(f) as h:
            for line in h:
                r = json.loads(line)
                rows.append((r["stnId"], r["tm"], r.get("avgTa"), r.get("minTa"), r.get("maxTa"), r.get("sumRn")))
    w = pd.DataFrame(rows, columns=["stn", "date", "ta", "tmin", "tmax", "rain"]).drop_duplicates(["stn", "date"])
    w["date"] = pd.to_datetime(w.date)
    for c in ("ta", "tmin", "tmax", "rain"):
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w["rain"] = w.rain.fillna(0.0)
    d = w.groupby("date")[["ta", "tmin", "tmax", "rain"]].mean().asfreq("D").interpolate(limit=3)
    base = d[CLIM[0]:CLIM[1]]
    clim = base.groupby(base.index.dayofyear).mean().reindex(range(1, 367)).interpolate().rolling(15, center=True, min_periods=1).mean()
    c = clim.reindex(d.index.dayofyear).set_axis(d.index)
    out = pd.DataFrame({
        "w_ta14": (d.ta - c.ta).rolling(14).mean(), "w_ta30": (d.ta - c.ta).rolling(30).mean(),
        "w_rain14": d.rain.rolling(14).sum() - c.rain.rolling(14).sum(), "w_rain30": d.rain.rolling(30).sum() - c.rain.rolling(30).sum(),
        "w_hot14": (d.tmax >= 33).rolling(14).sum(), "w_cold14": (d.tmin <= -8).rolling(14).sum(), "w_wet7": (d.rain >= 30).rolling(7).sum(),
    })
    return out.shift(1)


def one(key: str, g: pd.DataFrame) -> pd.DataFrame:
    x = g.set_index("date").x
    day, level = x.index, np.exp(x)
    ma = {n: np.log(level.rolling(f"{n}D").mean()) for n in (7, 30, 90)}
    f = pd.DataFrame({"key": key, "date": day, "now": x.to_numpy(), "ma7": ma[7].to_numpy(), "ma30": ma[30].to_numpy()})
    for h in (1, 3, 7, 14, 30, 60, 90):
        f[f"chg{h}"] = x.to_numpy() - before(x, day - pd.Timedelta(days=h), 5 if h <= 3 else 10)
    for n in (7, 30, 90):
        f[f"vs_ma{n}"] = (x - ma[n]).to_numpy()
    f["vol30"] = x.diff().rolling(20, min_periods=10).std().to_numpy()
    f["nobs60"] = pd.Series(1.0, index=day).rolling("60D").sum().to_numpy()
    gap = np.r_[999, np.diff(day).astype("timedelta64[D]").astype(int)]
    start = pd.Series(np.where(gap > 45, 1, 0), index=day).cumsum()
    f["gap"] = np.clip(gap, 0, 60)
    f["in_season"] = (day - day.to_series().groupby(start.to_numpy()).transform("min")).dt.days.to_numpy().clip(0, 400)
    y1 = lambda s, k, shift=0: before(s, day - pd.Timedelta(days=365 * k - shift), 20)  # noqa: E731
    f["yoy"] = ma[7].to_numpy() - y1(ma[30], 1)
    f["norm_dev"] = ma[7].to_numpy() - past_years(lambda k: y1(ma[30], k))
    for extra in ("mid", "spread", "seoul"):
        v = g[extra].to_numpy()
        f[{"mid": "mid_gap", "spread": "spread", "seoul": "seoul_gap"}[extra]] = v if extra == "spread" else (x.to_numpy() - v if extra == "mid" else v - x.to_numpy())
    if "heads" in g and g.heads.notna().any():  # 축산: 최근 7일·30일 도축 마릿수(지난 1년 같은 길이 평균 대비 로그)
        hd = pd.Series(g.heads.to_numpy(), index=day)
        for n, name in ((7, "heads_week"), (30, "heads_month")):
            r = hd.rolling(f"{n}D").sum()
            f[name] = np.log(r / r.rolling("365D", min_periods=120).mean()).to_numpy()
    else:
        f["heads_week"] = f["heads_month"] = np.nan
    f["mid_gap_chg7"] = f.mid_gap.to_numpy() - before(pd.Series(f.mid_gap.to_numpy(), index=day), day - pd.Timedelta(days=7), 10)
    month = day.to_period("M")
    grp = level.groupby(month)
    monthly = np.log(grp.mean())[grp.size() >= MIN_MONTH_DAYS]
    done = monthly[monthly.index < month[-1]]  # 끝나지 않은 달은 정답이 없다
    f["dom"] = day.day / day.days_in_month
    f["mtd_gap"] = (x - np.log(grp.cumsum() / (grp.cumcount() + 1))).to_numpy()
    # 대상별 정답과 계절 재료
    for t, h in DAYS.items():
        f[f"y_{t}"] = after(x, day + pd.Timedelta(days=h))
        f[f"known_{t}"] = day + pd.Timedelta(days=h + 3)
    cum = np.concatenate([[0], level.cumsum().to_numpy()])
    for t, n in AVGS.items():
        lo, hi = day.searchsorted(day, side="right"), day.searchsorted(day + pd.Timedelta(days=n), side="right")
        cnt, full = hi - lo, day + pd.Timedelta(days=n) <= day[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            f[f"y_{t}"] = np.where((cnt >= (3 if n == 7 else 15)) & full, np.log((cum[hi] - cum[lo]) / np.maximum(cnt, 1)), np.nan)
        f[f"known_{t}"] = day + pd.Timedelta(days=n)
    for t in (*DAYS, *AVGS):
        h = DAYS.get(t) or MID[t]
        then = lambda k, h=h: y1(ma[7], k, h + 3)  # noqa: E731  k해 전 같은 시기 목표 무렵의 수준
        f[f"U_{t}"] = past_years(lambda k: then(k) - y1(ma[7], k))
        f[f"N_{t}"] = past_years(then)
        f[f"L_{t}"] = then(1)
    for t, k in MONS.items():
        goal = month + k
        f[f"y_{t}"] = done.reindex(goal).to_numpy()
        f[f"known_{t}"] = goal.to_timestamp(how="end").normalize()
        mon = lambda j, goal=goal: monthly.reindex(goal - 12 * j).to_numpy()  # noqa: E731
        f[f"U_{t}"] = past_years(lambda j: mon(j) - y1(ma[7], j))
        f[f"N_{t}"] = past_years(mon)
        f[f"L_{t}"] = mon(1)
    return f


def build(series: pd.DataFrame, meta: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    f = pd.concat([one(k, g) for k, g in series.groupby("key", sort=False) if len(g) >= 60], ignore_index=True)
    f = f.merge(meta[["key", "cat", "kind"]], on="key")
    doy = f.date.dt.dayofyear.to_numpy() * 2 * np.pi / 365.25
    f = f.assign(sin1=np.sin(doy), cos1=np.cos(doy), sin2=np.sin(2 * doy), cos2=np.cos(2 * doy), dow=f.date.dt.dayofweek)
    nxt, prv = festival_days(pd.DatetimeIndex(f.date))
    f = f.assign(to_festival=nxt, from_festival=prv)
    # 같은 부류 다른 줄의 최근 변화(자기 줄과 대표 줄은 뺀다)
    own = f[(f.kind != "rep") & (f["cat"] != "live")]
    for h in (7, 30):
        c = f"chg{h}"
        tot = own.groupby(["date", "cat"])[c].agg(["sum", "count"]).rename(columns={"sum": "s", "count": "n"})
        allc = own.groupby("date")[c].agg(["sum", "count"]).rename(columns={"sum": "S", "count": "N"})
        j = f[["date", "cat", "kind", c]].join(tot, on=["date", "cat"]).join(allc, on="date")
        mine = np.where((j.kind != "rep") & (j["cat"] != "live") & j[c].notna(), 1, 0)
        v = np.nan_to_num(j[c].to_numpy()) * mine
        with np.errstate(invalid="ignore", divide="ignore"):
            f[f"cat_chg{h}"] = np.where(j.n - mine > 0, (j.s - v) / (j.n - mine), np.nan)
            f[f"all_chg{h}"] = np.where(j.N - mine > 0, (j.S - v) / (j.N - mine), np.nan)
    return f.join(weather(data_dir), on="date")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    f = build(pd.read_parquet(a.out / "series8.parquet"), pd.read_csv(a.out / "series_meta.csv"), a.data_dir)
    f.to_parquet(a.out / "frame8.parquet")
    print(f.shape, f.key.nunique(), f.date.min(), f.date.max())
    print(f.filter(regex="^(chg|vs_|yoy|norm|U_|N_|w_|cat_|mid)").notna().mean().round(2).to_string())
