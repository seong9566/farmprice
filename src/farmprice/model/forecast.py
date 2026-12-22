"""양파·마늘의 다음 해 월별 도매가·소매가 예측.

예측 시점은 매년 12월이다. 11월까지의 가격, 농업관측센터 12월호, 그해 여름에 발표된
생산량만 쓴다. 달을 두 구간으로 나눠 다르게 계산한다.

- 묵은 저장분이 팔리는 달: 11월 가격이 그대로 이어진다고 본다.
- 햇작물이 나온 뒤: 최근 5년 같은 달 평균 × (예상 생산량 ÷ 최근 5년 평균 생산량)^탄력성.
  예상 생산량 = 12월호 재배면적 × 최근 5년 평균 단수. 탄력성(생산량이 1% 늘 때 가격이
  몇 % 내리는지)은 예측 대상 연도보다 앞선 해의 실제 생산량과 가격으로만 구한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np
import pandas as pd

from farmprice.model.panel import ITEMS, krei_december

MARKETS = ("wholesale", "retail")
NORMAL_YEARS = 5
MIN_NORMAL_YEARS = 3  # 가격 자료가 2010년부터라 초기 연도는 3년 평균도 허용한다
FIRST_BACKTEST_YEAR = 2017
INTERVAL = 0.8
# 구간 이름과 마지막 달. 첫 구간은 전년도 저장분이 팔리는 달이다.
SEASONS = {
    "onion": (("old", 3), ("early", 6), ("main", 12)),
    "garlic": (("old", 5), ("main", 12)),
}


def season(item: str, month: int) -> str:
    return next(name for name, last in SEASONS[item] if month <= last)


@dataclass(frozen=True)
class Supply:
    """한 품목의 연도별 생산량과 12월호 재배면적."""

    production: pd.Series
    crop_yield: pd.Series
    planned_area: pd.Series

    @classmethod
    def from_panel(cls, panel: pd.DataFrame, item: str) -> "Supply":
        yearly = panel[panel["item"] == item].drop_duplicates("year").set_index("year")
        yearly = yearly[["area_ha", "production_t"]]
        # KOSIS에 아직 안 올라온 최근 연도만 발표 기사 값으로 채운다.
        path = resources.files("farmprice.model") / "supply_supplement.csv"
        with path.open(encoding="utf-8") as f:
            extra = pd.read_csv(f)
        extra = extra[extra["item"] == item].set_index("year")[yearly.columns]
        yearly = yearly.combine_first(extra).dropna()
        krei = krei_december()
        planned = krei[krei["item"] == item].set_index("target_year").area_ha
        return cls(yearly.production_t, yearly.production_t / yearly.area_ha, planned)

    def _normal(self, series: pd.Series, year: int) -> float:
        past = series[(series.index < year) & (series.index >= year - NORMAL_YEARS)]
        if len(past) < MIN_NORMAL_YEARS or past.index.max() != year - 1:
            raise ValueError(f"{year}년 예측에 필요한 전년까지의 생산 통계가 없습니다")
        return float(np.log(past).mean())

    def actual_gap(self, year: int) -> float:
        """실제 생산량이 최근 5년 평균과 다른 정도(로그)."""
        return float(np.log(self.production[year])) - self._normal(self.production, year)

    def expected_gap(self, year: int) -> float:
        """전년 12월에 예상할 수 있었던 생산량이 최근 5년 평균과 다른 정도(로그)."""
        area = self.planned_area.get(year, np.nan)
        if np.isnan(area):
            raise ValueError(f"{year}년산 재배면적 전망이 krei_december.csv에 없습니다")
        expected = np.log(area) + self._normal(self.crop_yield, year)
        return float(expected) - self._normal(self.production, year)


def _log_prices(panel: pd.DataFrame, item: str, market: str) -> pd.Series:
    df = panel[panel["item"] == item].dropna(subset=[market])
    return np.log(df.set_index("month")[market])


def _normal_price(prices: pd.Series, year: int, month: int) -> float:
    past = [prices.get(pd.Period(year=y, month=month, freq="M")) for y in
            range(year - NORMAL_YEARS, year)]
    past = [p for p in past if p is not None]
    return float(np.mean(past)) if len(past) >= MIN_NORMAL_YEARS else np.nan


def _elasticity(prices: pd.Series, supply: Supply, item: str, name: str, year: int) -> float:
    gaps, moves = [], []
    for period, price in prices.items():
        if period.year >= year or season(item, period.month) != name:
            continue
        normal = _normal_price(prices, period.year, period.month)
        if not np.isnan(normal):
            gaps.append(supply.actual_gap(period.year))
            moves.append(price - normal)
    x, y = np.array(gaps), np.array(moves)
    if len(x) == 0:
        raise ValueError(f"{year}년 이전 가격 자료가 부족합니다")
    return min(0.0, float(x @ y / (x @ x)))  # 생산이 늘면 가격이 오르는 관계는 허용하지 않는다


def predict_year(panel: pd.DataFrame, item: str, market: str, year: int) -> pd.DataFrame:
    """전년 11월까지의 가격으로 전년 12월과 그해 1~12월을 예측한다."""
    prices = _log_prices(panel, item, market)
    cutoff = pd.Period(year=year - 1, month=11, freq="M")
    prices = prices[prices.index <= cutoff]
    if cutoff not in prices.index:
        raise ValueError(f"{cutoff} 가격이 없어 {year}년을 예측할 수 없습니다")
    supply = Supply.from_panel(panel, item)
    last = prices[cutoff]
    elasticity = {
        name: _elasticity(prices, supply, item, name, year)
        for name, _ in SEASONS[item] if name != "old"
    }
    rows = []
    for month in pd.period_range(cutoff + 1, periods=13, freq="M"):
        name = "old" if month.year < year else season(item, month.month)
        if name == "old":
            value = last
        else:
            normal = _normal_price(prices, year, month.month)
            value = normal + elasticity[name] * supply.expected_gap(year)
        rows.append({"item": item, "market": market, "target_year": year, "month": month,
                     "season": name, "log_price": value})
    return pd.DataFrame(rows)


def backtest(panel: pd.DataFrame, last_year: int) -> pd.DataFrame:
    """과거 각 해를 전년 12월에 예측했다고 치고 실제 가격, 단순 방법 세 가지와 비교한다."""
    frames = []
    for item in ITEMS:
        for market in MARKETS:
            prices = _log_prices(panel, item, market)
            for year in range(FIRST_BACKTEST_YEAR, last_year + 1):
                df = predict_year(panel, item, market, year)
                known = prices[prices.index <= pd.Period(year=year - 1, month=11, freq="M")]
                df["actual"] = np.exp(df.month.map(prices))
                df["model"] = np.exp(df.log_price)
                # 전년 12월 값은 예측 시점에 아직 없으므로 11월 가격으로 대신한다.
                df["same_month_last_year"] = np.exp(
                    [known.get(m - 12, known.iloc[-1]) for m in df.month])
                df["five_year_mean"] = np.exp(
                    [_normal_price(known, m.year, m.month) for m in df.month])
                df["november_price"] = np.exp(known.iloc[-1])
                frames.append(df.drop(columns="log_price"))
    return pd.concat(frames, ignore_index=True).dropna(subset=["actual"])


METHODS = ("model", "same_month_last_year", "five_year_mean", "november_price")


def accuracy(tested: pd.DataFrame) -> pd.DataFrame:
    """방법별 평균 오차율(%). 전년 12월은 빼고 그해 1~12월만 센다."""
    df = tested[tested.month.dt.year == tested.target_year]
    errors = df[list(METHODS)].sub(df.actual, axis=0).abs().div(df.actual, axis=0) * 100
    keyed = pd.concat([df[["item", "market", "season"]], errors], axis=1)
    total = keyed.assign(season="all")
    return (pd.concat([total, keyed]).groupby(["item", "market", "season"])[list(METHODS)]
            .mean().round(1).reset_index())


def _spread(tested: pd.DataFrame) -> pd.Series:
    """구간별로 과거 예측의 80%가 들어오는 로그 오차 폭."""
    error = np.log(tested.model / tested.actual).abs()
    keys = [tested["item"], tested.market, tested.season]
    return error.groupby(keys).quantile(INTERVAL)


def interval_coverage(tested: pd.DataFrame) -> pd.DataFrame:
    """한 해를 빼고 구한 범위에 그해 실제 가격이 들어온 비율(%)."""
    hits = []
    for year in tested.target_year.unique():
        spread = _spread(tested[tested.target_year != year]).rename("spread").reset_index()
        df = tested[tested.target_year == year].merge(spread, on=["item", "market", "season"])
        df["hit"] = np.log(df.model / df.actual).abs() <= df.spread
        hits.append(df)
    out = pd.concat(hits).groupby(["item", "market"]).hit.mean() * 100
    return out.round(0).reset_index()


def forecast(panel: pd.DataFrame, year: int, tested: pd.DataFrame) -> pd.DataFrame:
    """중간값과 낮은값·높은값(원/kg, 10원 단위)."""
    spread = _spread(tested)
    frames = [predict_year(panel, item, market, year) for item in ITEMS for market in MARKETS]
    df = pd.concat(frames, ignore_index=True)
    width = np.array([spread[key] for key in zip(df["item"], df.market, df.season)])
    for column, shift in (("mid", 0), ("low", -width), ("high", width)):
        df[column] = (np.exp(df.log_price + shift) / 10).round().astype(int) * 10
    return df[["item", "market", "month", "season", "mid", "low", "high"]]
