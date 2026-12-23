"""일별 도매가를 품목마다 하나의 줄로 만들고, 예측 기간별 정답과 특징을 계산한다.

가격은 aT 5대 도시 중도매 상품 가격(원/kg)의 로그다. 품종이 바뀌는 날의 가격 차이를 등락으로 세지 않도록
품목마다 한 품종만 쓴다(마늘은 2018-01에 깐마늘(국산)이 대서로 이름이 바뀌어 잇는다). 한우·돼지는 일별
경락가가 일부 기간만 있어 data_livestock으로 따로 만든다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model.panel import load_raw

CITIES = ("1101", "2100", "2200", "2401", "2501")
SERIES = {  # 품종 우선순위. 앞의 것이 있는 날은 앞의 것만 쓴다
    "onion": ("양파", "햇양파"),
    "garlic": ("깐마늘(국산)", "깐마늘(대서)", "햇깐마늘(대서)"),
    "apple": ("후지",),
    "pear": ("신고",),
}
HORIZONS = (1, 3, 7, 14, 21, 30, 60, 90, 120, 180, 270, 365)
MAX_WAIT = 3  # 목표일이 휴일이면 사흘 안의 다음 조사일을 쓴다. 더 길면 채점하지 않는다
MIN_CITIES = 4


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def city_prices(raw: pd.DataFrame, item: str, grade: str = "상품") -> pd.DataFrame:
    """날짜 × 도시 로그 가격(원/kg)."""
    d = raw[(raw.se_nm == "중도매") & (raw.grd_nm == grade) & (raw.unit == "kg")
            & raw.sgg_cd.astype(str).isin(CITIES) & raw.vrty_nm.isin(SERIES[item])]
    d = d.assign(p=_num(d.exmn_dd_avg_prc) / _num(d.unit_sz), date=pd.to_datetime(d.exmn_ymd.astype(str)))
    d = d[d.p > 0].drop_duplicates(["date", "sgg_cd", "vrty_nm"], keep="last")
    d["rank"] = d.vrty_nm.map({v: i for i, v in enumerate(SERIES[item])})
    d = d.sort_values("rank").drop_duplicates(["date", "sgg_cd"])
    return np.log(d.pivot(index="date", columns="sgg_cd", values="p").sort_index())


def fill_cities(p: pd.DataFrame) -> pd.DataFrame:
    """한두 도시가 빠진 날은 그 도시의 앞 조사 가격(최대 5번)을 이어 평균이 흔들리지 않게 한다."""
    return p.ffill(limit=5)[p.notna().sum(axis=1) >= MIN_CITIES]


def daily_index(raw: pd.DataFrame, item: str) -> pd.DataFrame:
    """date별 price(로그, 5개 도시 평균), mid(중품), seoul, spread(도시 사이 표준편차)."""
    top = fill_cities(city_prices(raw, item))
    mid = fill_cities(city_prices(raw, item, "중품"))
    return pd.DataFrame({"price": top.mean(axis=1), "mid": mid.mean(axis=1), "seoul": top["1101"],
                         "spread": top.std(axis=1)}).dropna(subset=["price"])


def at_or_after(s: pd.Series, when: pd.DatetimeIndex, wait: int = MAX_WAIT) -> np.ndarray:
    pos = s.index.searchsorted(when)
    out = np.full(len(when), np.nan)
    ok = pos < len(s)
    near = np.zeros(len(when), bool)
    near[ok] = (s.index[pos[ok]] - when[ok]).days <= wait
    out[near] = s.to_numpy()[pos[near]]
    return out


def at_or_before(s: pd.Series, when: pd.DatetimeIndex, wait: int = 10) -> np.ndarray:
    pos = s.index.searchsorted(when, side="right") - 1
    out = np.full(len(when), np.nan)
    ok = pos >= 0
    near = np.zeros(len(when), bool)
    near[ok] = (when[ok] - s.index[pos[ok]]).days <= wait
    out[near] = s.to_numpy()[pos[near]]
    return out


def targets(price: pd.Series) -> pd.DataFrame:
    """그날까지 아는 시점(origin)마다 앞으로의 로그 가격. 기간 평균은 원 가격의 평균을 다시 로그로 바꾼다."""
    day = price.index
    out = {f"d{h}": at_or_after(price, day + pd.Timedelta(days=h)) for h in HORIZONS}
    level = np.exp(price)
    cum = np.concatenate([[0], level.cumsum().to_numpy()])
    for n, least in ((7, 3), (30, 15)):
        lo, hi = day.searchsorted(day, side="right"), day.searchsorted(day + pd.Timedelta(days=n), side="right")
        count = hi - lo
        full = day + pd.Timedelta(days=n) <= day[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"avg{n}"] = np.where((count >= least) & full, np.log((cum[hi] - cum[lo]) / count), np.nan)
    month = day.to_period("M")
    monthly = np.log(level.groupby(month).mean())[level.groupby(month).size() >= 10]
    done = monthly.index[monthly.index < month[-1]]  # 아직 끝나지 않은 달은 정답이 없다
    out["next_month"] = monthly[done].reindex(month + 1).to_numpy()
    return pd.DataFrame(out, index=day)


def target_end(day: pd.DatetimeIndex, target: str) -> pd.DatetimeIndex:
    """정답이 모두 나온 날. 학습에는 이 날이 예측 시점보다 앞선 것만 쓴다."""
    if target == "next_month":
        return ((day.to_period("M") + 1).to_timestamp(how="end")).normalize()
    if target.startswith("avg"):
        return day + pd.Timedelta(days=int(target[3:]))
    return day + pd.Timedelta(days=int(target[1:]) + MAX_WAIT)


def usual_move(price: pd.Series, target: str, years: int = 5) -> np.ndarray:
    """앞선 다섯 해 같은 날부터 같은 기간 동안 오른 정도의 평균(로그). 정답이 이미 나온 해만 쓴다."""
    t = targets(price)[target] - price
    day = price.index
    past = []
    for k in range(1, years + 1):
        ref = day - pd.DateOffset(years=k)
        near = t.dropna().rolling(5, center=True, min_periods=1).median()
        # 가운데 창이 이틀 뒤까지 보므로, 한 해보다 긴 예측은 정답이 나온 해만 남긴다
        v = at_or_before(near, ref, 7)
        v[target_end(ref, target) + pd.Timedelta(days=8) >= day] = np.nan
        past.append(v)
    a = np.array(past)
    few = np.isfinite(a).sum(axis=0) < 3
    with np.errstate(invalid="ignore"):
        m = np.where(few, np.nan, np.nansum(a, axis=0) / np.maximum(np.isfinite(a).sum(axis=0), 1))
    return m


def normal_level(price: pd.Series, years: int = 5) -> np.ndarray:
    """앞선 다섯 해 같은 때(앞뒤 7일)의 평균 로그 가격."""
    smooth = price.rolling("15D").mean()  # ref+7일까지의 뒤쪽 창이라 한 해 전 자료만 쓴다
    a = np.array([at_or_before(smooth, price.index - pd.DateOffset(years=k) + pd.Timedelta(days=7))
                  for k in range(1, years + 1)])
    few = np.isfinite(a).sum(axis=0) < 3
    return np.where(few, np.nan, np.nansum(a, axis=0) / np.maximum(np.isfinite(a).sum(axis=0), 1))


def price_features(d: pd.DataFrame) -> pd.DataFrame:
    """그날까지의 가격만으로 만든 특징."""
    p, day = d.price, d.index
    out = {f"chg{k}": p.to_numpy() - at_or_before(p, day - pd.Timedelta(days=k)) for k in (1, 3, 7, 14, 30, 60, 90)}
    out["vs_ma7"] = p - p.rolling("7D").mean()
    out["vs_ma30"] = p - p.rolling("30D").mean()
    out["vs_normal"] = p.to_numpy() - normal_level(p)
    gap = p - d.mid
    out["grade_gap"] = gap - gap.rolling("365D", min_periods=60).mean()
    lead = d.seoul - p
    out["seoul_gap"] = lead - lead.rolling("365D", min_periods=60).mean()
    out["city_spread"] = d.spread - d.spread.rolling("365D", min_periods=60).mean()
    step = p.diff()
    out["vol30"] = step.rolling("30D", min_periods=8).std()
    return pd.DataFrame(out, index=day)


def load(data_dir: Path, item: str) -> pd.DataFrame:
    return daily_index(load_raw(data_dir, "region_price", item), item)
