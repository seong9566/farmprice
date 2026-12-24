"""사과·배 도매가 예측. 방법을 고른 시험과 정확도는 docs/fruit.md.

각 예측은 그 시점까지 나온 가격과 발표만 쓴다. 모든 가격은 로그로 다룬다.
"""

from __future__ import annotations

from copy import copy
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model.forecast import _normal_price, ym
from farmprice.model.panel import _city_mean, load_raw, yearly_supply
from farmprice.model.weekly import WINDOW

ITEMS = ("apple", "pear")
OLD_LAST = 7  # 전년도 저장분이 팔리는 마지막 달. 8월부터 햇과일이다.
FIRST_YEAR = 2013  # 2013~2016년은 오차 폭을 배우는 데만 쓴다
SCORE_FROM = 2017
# aT 조사에서 달마다 쓰는 품종. 나머지 달은 후지·신고다.
AT_VARIETY = {"apple": {8: "쓰가루(아오리)", 9: "홍로", 10: "홍로"}, "pear": {8: "원황"}}
AT_MAIN = {"apple": "후지", "pear": "신고"}
AT_KIND = {"wholesale": ("중도매", "kg"), "retail": ("소매", "개")}
SIMPLE = ("current", "last_year", "five_year_mean")
METHODS = (*SIMPLE, "mean_now_5y", "season_full", "season_half", "supply_calc", "onion_rule", "garlic_rule",
           "season_supply", "season_fade")
# 도매가 방법. 배는 docs/fruit.md, 사과는 docs/error-reduction.md에서 정했다.
METHOD = {"apple": "first_season", "pear": "season_supply"}
WEEKLY = ("apple",)  # 최근 7일 도매가로 매주 다시 예측하는 과일. 배는 시험에서 떨어졌다(docs/error-reduction.md)
CITIES = 5
QUANTILE = 0.9  # 0.8로는 사과가 실제로 71%만 들어와 넓혔다
FIRST_MONTH = "2024-01"  # 저장소가 공개라 화면에 쓰는 달만 옮긴다


def variety_of(item: str, month: int) -> str:
    return AT_VARIETY[item].get(month, AT_MAIN[item])


def load_prices(data_dir: Path, item: str, market: str = "wholesale") -> pd.Series:
    """aT 조사의 월별 상품 가격. 도매는 원/kg, 소매는 원/개다."""
    raw = load_raw(data_dir, "monthly_price", item)
    month = pd.Series(pd.PeriodIndex(raw.exmn_ym, freq="M"), index=raw.index)
    kind, unit = AT_KIND[market]
    df = raw.assign(month=month, kg=raw.pmm_avgprc.astype(float) / raw.unit_sz.astype(float))
    df = df[(df.se_nm == kind) & (df.unit == unit) & (df.grd_nm == "상품") & (df.kg > 0)
            & (df.vrty_nm == month.dt.month.map(lambda m: variety_of(item, m)))]
    return _city_mean(df).dropna().sort_index()


def load_supply(data_dir: Path, item: str) -> pd.DataFrame:
    """손으로 채우는 fruit_supply.csv의 면적과 생산량을, 받아 둔 KOSIS 값이 있으면 그 값으로 바꾼다."""
    with (resources.files("farmprice.model") / "fruit_supply.csv").open(encoding="utf-8") as f:
        supply = pd.read_csv(f).query("item == @item").set_index("year").drop(columns="item")
    raw = load_raw(data_dir, "kosis_area", item)
    # 예전에 받은 폴더에는 다른 통계표도 섞여 있다.
    found = yearly_supply(raw[raw.TBL_ID == "DT_1ET0292"])
    found = pd.DataFrame({"area_ha": found.area_ha, "production_kt": (found.production_t / 1000).round(1)})
    return found[found.index.isin(supply.index)].combine_first(supply)


class Fruit:
    def __init__(self, prices: pd.Series, supply: pd.DataFrame, item: str, market: str = "wholesale"):
        self.item, self.market = item, market
        self.prices = np.log(prices)
        self.supply = supply
        # 과거를 시험할 때 켠다. 12월 하순에야 나오는 그해 통계를 12월 초 예측에 쓰지 않는다.
        self.settled = False

    def production(self, year: int, cut: pd.Period) -> float:
        """cut 다음 달 초에 알 수 있는 year년산 생산량(천 톤).

        통계는 그해 12월 하순에 나오므로 이듬해 1월 예측부터 쓴다. 그 전에는 그 달까지 나온 월보 전망,
        7월 전에는 전년 12월호 재배면적 × 최근 5년 평균 단수를 쓴다.
        """
        now, s = cut + 1, self.supply
        if now >= ym(year + 1, 1) and np.isfinite(s.production_kt.get(year, np.nan)):
            return s.production_kt[year]
        if now >= ym(year, 7):
            months = [m for m in range(7, 13) if ym(year, m) <= now]
            told = s.loc[year, [f"est_{m}_kt" for m in months]].dropna()
            if len(told):
                return told.iloc[-1]
        past = s.loc[year - 5:year - 1]
        unreleased = self.settled and now < ym(year, 1)
        if now <= ym(year, 1) and (unreleased or np.isnan(past.production_kt.get(year - 1, np.nan))):
            past = past.iloc[:-1]
        area = s.planned_area_ha[year]
        return area * float((past.production_kt / past.area_ha).mean())

    def gap(self, year: int, cut: pd.Period) -> float:
        """생산량이 앞선 5년 평균과 다른 정도(로그)."""
        past = [self.production(y, cut) for y in range(year - 5, year) if y >= 2005]
        return float(np.log(self.production(year, cut)) - np.mean(np.log(past)))

    def elasticity(self, cut: pd.Period, old: bool) -> float:
        """생산량이 1% 많을 때 가격이 몇 % 달라지는지. 지나간 해의 확정 생산량으로만 구한다."""
        x, y = [], []
        for month, price in self.prices[self.prices.index <= cut].items():
            if (month.month <= OLD_LAST) != old:
                continue
            crop = month.year - old
            if crop < 2008 or ym(crop + 1, 1) > cut + 1:
                continue
            normal = _normal_price(self.prices[self.prices.index < month], month)
            if np.isfinite(normal):
                x.append(self.gap(crop, ym(crop + 1, 1)))
                y.append(price - normal)
        x, y = np.array(x), np.array(y)
        return min(0.0, float(x @ y / (x @ x))) if len(x) else 0.0

    def predict(self, year: int, cut: pd.Period, methods=METHODS) -> pd.DataFrame:
        known = self.prices[self.prices.index <= cut]
        last, at = known.iloc[-1], known.index[-1]
        normal = lambda m: _normal_price(known[known.index < m], m)  # noqa: E731
        slopes = {old: self.elasticity(cut, old) for old in (True, False)}

        def by_supply(m: pd.Period) -> float:
            old = m.month <= OLD_LAST
            return normal(m) + slopes[old] * self.gap(m.year - old, cut)

        now_gap, now_dev = last - by_supply(at), last - normal(at)
        rows = []
        for m in pd.period_range(cut + 1, ym(year, 12), freq="M"):
            if m.month not in self.prices.index.month:
                continue
            h, old, n, s = (m - cut).n, m.month <= OLD_LAST, normal(m), by_supply(m)
            stored = old or m.year < year  # 지금 창고에 있는 것이 팔리는 달
            values = {
                "current": last, "last_year": known.get(m - 12, last), "five_year_mean": n,
                "mean_now_5y": (last + n) / 2, "season_full": n + now_dev,
                "season_half": last + (n - normal(at)) / 2, "supply_calc": s,
                "onion_rule": last if stored else s + 0.8 ** h * now_gap,
                "garlic_rule": last if stored else s + 0.9 ** h * now_gap,
                "season_supply": n + now_dev if stored else s + 0.8 ** h * now_gap,
                "season_fade": n + 0.9 ** h * now_dev,
            }
            # 11월은 햇사과가 몰려 싼 달이라 그 가격이 이어진다고 보면 이듬해 봄·여름을 늘 낮게 예측한다.
            values["first_season"] = values["season_full" if stored and cut.month == 11 else "onion_rule"]
            rows.append({"item": self.item, "market": self.market, "year": year, "cut": cut, "month": m, "h": h,
                         "stored": stored, "actual": self.prices.get(m, np.nan), **{k: values[k] for k in methods}})
        return pd.DataFrame(rows)


def daily_wholesale(raw: pd.DataFrame, item: str) -> pd.DataFrame:
    """그달에 쓰는 품종의 도시별 일별 중도매가(상품, 로그 원/kg)."""
    date = pd.to_datetime(raw.exmn_ymd.astype(str))
    price = pd.to_numeric(raw.exmn_dd_avg_prc, errors="coerce") / pd.to_numeric(raw.unit_sz, errors="coerce")
    keep = ((raw.se_nm == "중도매") & (raw.grd_nm == "상품") & (raw.unit == "kg") & (price > 0)
            & (raw.vrty_nm == date.dt.month.map(lambda m: variety_of(item, m))))
    return pd.DataFrame({"city": raw.sgg_cd.astype(str), "date": date, "p": np.log(price.where(price > 0))})[keep]


def recent_price(day: pd.DataFrame, on: int) -> pd.Series:
    """달마다 on일까지 최근 7일의 다섯 도시 평균 가격(로그)."""
    d = day.date.dt.day
    use = day[(d <= on) & (d > on - WINDOW)]
    by_city = use.p.groupby([use.date.dt.to_period("M"), use.city]).mean().unstack()
    return by_city[by_city.count(axis=1) == CITIES].mean(axis=1)  # 도시가 빠진 달은 평균이 흔들려 쓰지 않는다


def restart(fruit: Fruit, year: int, cut: pd.Period, now: float, methods=METHODS) -> pd.DataFrame:
    """cut 다음 달 가격이 now(로그)인 것으로 보고 한 달 뒤에서 다시 예측한다.

    생산량은 cut까지 나온 것만 쓴다. 결과의 h는 처음 predict와 같이 cut부터 센다.
    """
    at = cut + 1
    ahead = Fruit(np.exp(fruit.prices[fruit.prices.index <= cut]), fruit.supply, fruit.item, fruit.market)
    ahead.prices[at] = now
    ahead.production = lambda y, c: fruit.production(y, min(c, cut))
    first = fruit.predict(year, cut, methods).iloc[:1]
    first = first.assign(**dict.fromkeys(methods, now))
    if at == ym(year, 12):
        return first
    later = ahead.predict(year, at, methods)
    later = later.assign(cut=cut, h=later.h + 1, actual=[fruit.prices.get(m, np.nan) for m in later.month])
    return pd.concat([first, later], ignore_index=True)


def weekly_predict(fruit: Fruit, year: int, cut: pd.Period, now: float, method: str) -> pd.DataFrame:
    """12월에는 이번 달 값만 최근 가격으로 바꾼다. 그 뒤 달까지 바꾸면 계절을 넣은 12월 초 예측보다 나빴다."""
    if cut.month != 11:
        return restart(fruit, year, cut, now, (method,))
    out = fruit.predict(year, cut, (method,))
    out.loc[out.h == 1, method] = now
    return out


def backtest(fruit: Fruit, last_year: int, methods=METHODS) -> pd.DataFrame:
    """전년 12월 초(11월 가격까지)부터 그해 11월 초까지 매달 예측한다."""
    fruit = copy(fruit)
    fruit.settled = True
    frames = [fruit.predict(year, cut, methods) for year in range(FIRST_YEAR, last_year + 1)
              for cut in pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M")]
    return pd.concat(frames, ignore_index=True).dropna(subset=["actual"])


def width(tested: pd.DataFrame, method: str, quantile: float = 0.8) -> pd.Series:
    """저장분·햇과일과 예측 거리별로 과거 예측의 quantile만큼이 들어오는 로그 오차 폭."""
    gap = (tested[method] - tested.actual).abs()
    return gap.groupby([tested.stored, tested.h > 3]).quantile(quantile)


def _round_price(log: pd.Series) -> pd.Series:
    return (np.exp(log) / 10).round().astype(int) * 10


def _whole(log: pd.Series) -> pd.Series:
    return np.exp(log).round().astype(int)


def web_tables(fruit: Fruit, year: int, cut: pd.Period, now: float | None = None,
               running: float | None = None) -> dict[str, pd.DataFrame]:
    """cut 가격까지 알고 그해 12월까지 예측한 결과와, 화면에 함께 보일 지난 가격·성적·생산량.

    now(로그)는 cut 다음 달의 최근 7일 도매가다. 있으면 그 가격에서 출발한다.
    running(로그)은 cut 다음 달의 평균 어림(weekly.month_so_far)이다. 있으면 그 달 값만 이것으로 바꾼다.
    """
    item, method = fruit.item, METHOD[fruit.item]
    tested = backtest(fruit, year - 1, (method,))
    future = fruit.predict(year, cut, (method,)) if now is None else weekly_predict(fruit, year, cut, now, method)
    if running is not None:
        future.loc[future.h == 1, method] = running
    limit = width(tested, method, QUANTILE)
    shift = np.array([limit[k] for k in zip(future.stored, future.h > 3)])
    past = fruit.prices[(fruit.prices.index >= FIRST_MONTH) & (fruit.prices.index <= cut)]
    december = tested[(tested.cut.dt.month == 11) & (tested.year >= SCORE_FROM)]
    crops = (year - 1, year) if future.stored.any() else (year,)  # 묵은 과일이 다 팔리면 지난해 양은 뺀다
    return {
        "fruit_history": pd.DataFrame({
            "month": past.index, "item": item, "variety": [variety_of(item, m.month) for m in past.index],
            "wholesale": _whole(past).to_numpy()}),
        "fruit_forecast": pd.DataFrame({
            "item": item, "month": future.month, "variety": [variety_of(item, m.month) for m in future.month],
            "stored": future.stored, "mid": _round_price(future[method]),
            "low": _round_price(future[method] - shift), "high": _round_price(future[method] + shift)}),
        "fruit_backtest": pd.DataFrame({
            "item": item, "target_year": december.year, "month": december.month, "h": december.h,
            "actual": _whole(december.actual), "model": _whole(december[method])}),
        "fruit_supply": pd.DataFrame([
            {"item": item, "crop_year": y, "change_pct": round((np.exp(fruit.gap(y, cut)) - 1) * 100, 1)}
            for y in crops]),
    }
