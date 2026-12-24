"""양파·마늘의 월별 도매가·소매가 예측.

`cut` 달 가격까지 아는 시점에서 예측한다. 기본은 전년 11월(12월 초에 하는 첫 예측)이고, 해가 바뀐 뒤
매달 새 가격으로 다시 예측한다. 그 시점까지 나온 가격과 발표만 쓴다.

- 햇작물이 나오기 전: 전년도 저장분이 팔리므로 현재 가격이 이어진다고 본다.
- 햇작물이 나온 뒤: 최근 5년 같은 달 평균 × (생산량 ÷ 최근 5년 평균)^탄력성으로 계산하고, 현재 가격과
  계산값의 차이를 달마다 줄여 가며 더한다. 탄력성은 앞선 해의 실제 생산량과 가격으로만 구한다.
- 생산량: 7월 말 발표 전에는 12월호 재배면적 × 최근 5년 평균 단수, 발표 뒤에는 실제 값.
- 마늘은 생산량이 나온 뒤(8월 초 예측부터) 현재 가격이 계산값보다 잘 맞아 현재 가격을 쓴다.
- 깐마늘 도매가의 이번 달과 다음 달은 늘 현재 가격을 쓴다(NEAR).

규칙을 고른 근거는 docs/algorithm-design.md에 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np
import pandas as pd

from farmprice.model.panel import ITEMS, krei_december

MARKETS = ("wholesale", "retail")
BULB = "bulb"  # 통마늘 도매가. 마늘에만 있고 깐마늘과 같은 규칙을 쓴다(docs/garlic-bulb.md)
NORMAL_YEARS = 5
MIN_NORMAL_YEARS = 3  # 가격 자료가 2010년부터라 초기 연도는 3년 평균도 허용한다
FIRST_BACKTEST_YEAR = 2017
INTERVAL = 0.8
# 구간 이름과 마지막 달. 첫 구간은 전년도 저장분이 팔리는 달이다.
SEASONS = {
    "onion": (("old", 3), ("early", 6), ("main", 12)),
    "garlic": (("old", 5), ("main", 12)),
}

OLD_LAST = {item: seasons[0][1] for item, seasons in SEASONS.items()}
CARRY = {"onion": 0.8, "garlic": 0.9}  # 현재 가격과 계산값의 차이가 한 달 뒤 남는 비율
NEAR = {("garlic", "wholesale"): 2}  # 이 개월 수까지는 현재 가격이 계산값보다 잘 맞는다
PRODUCTION_KNOWN = 7  # 생산량은 7월 말에 발표되므로 7월 가격까지 아는 예측부터 쓴다


def markets_of(panel: pd.DataFrame, item: str) -> tuple[str, ...]:
    return (*MARKETS, BULB) if item == "garlic" and BULB in panel else MARKETS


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


def ym(year: int, month: int) -> pd.Period:
    return pd.Period(year=year, month=month, freq="M")


def _normal_price(known: pd.Series, month: pd.Period) -> float:
    """이미 아는 가격 중 같은 달의 가장 최근 다섯 해 평균(로그)."""
    past = [known[month - 12 * k] for k in range(1, NORMAL_YEARS + 2) if month - 12 * k in known.index]
    return float(np.mean(past[:NORMAL_YEARS])) if len(past) >= MIN_NORMAL_YEARS else np.nan


def crop_season(item: str, month: pd.Period, year: int) -> str:
    """year년산 기준 구간. old는 전년도 저장분, next는 year년산을 이듬해에 파는 저장분."""
    if month.year != year:
        return "next" if month.year > year else "old"
    return season(item, month.month)


class CropModel:
    def __init__(self, panel: pd.DataFrame, item: str, market: str):
        self.item, self.market = item, market
        self.prices = _log_prices(panel, item, market)
        self.supply = Supply.from_panel(panel, item)

    def elasticity(self, known: pd.Series, name: str, year: int) -> float:
        """생산량이 평균보다 1% 많을 때 가격이 몇 % 달라지는지. name은 저장분(next) 또는 햇작물 구간."""
        gaps, moves = [], []
        for month, price in known.items():
            in_old = month.month <= OLD_LAST[self.item]
            if name == "next":
                if not in_old:
                    continue
                crop_year = month.year - 1
            else:
                if month.year >= year or season(self.item, month.month) != name:
                    continue
                crop_year = month.year
            normal = _normal_price(known[known.index < month], month)
            first_gap = self.supply.production.index.min() + MIN_NORMAL_YEARS
            if not np.isnan(normal) and crop_year >= first_gap:
                gaps.append(self.supply.actual_gap(crop_year))
                moves.append(price - normal)
        x, y = np.array(gaps), np.array(moves)
        if len(x) == 0:
            return 0.0  # 배울 해가 없는 초기 연도는 생산량 효과를 넣지 않는다
        return min(0.0, float(x @ y / (x @ x)))  # 생산이 늘면 가격이 오르는 관계는 허용하지 않는다

    def predict(self, year: int, cut: pd.Period, gap: float | None = None) -> pd.DataFrame:
        """cut 다음 달부터 그해 12월까지. 생산량이 나온 뒤에는 이듬해 저장분이 팔리는 달까지."""
        if cut not in self.prices.index:
            raise ValueError(f"{cut} 가격이 없어 {year}년을 예측할 수 없습니다")
        known = self.prices[self.prices.index <= cut]
        last = known.iloc[-1]
        harvested = cut >= ym(year, PRODUCTION_KNOWN)
        if gap is None:
            gap = self.supply.actual_gap(year) if harvested else self.supply.expected_gap(year)
        slopes: dict[str, float] = {}

        def by_supply(month: pd.Period) -> float:
            """생산량으로 계산한 가격."""
            name = crop_season(self.item, month, year)
            # 전년도 저장분은 전년도 생산량을 따른다. 전년 11월은 그해 햇작물 구간이다.
            crop_gap = self.supply.actual_gap(year - 1) if name == "old" else gap
            if month.year < year:
                name = season(self.item, month.month)
            elif name == "old":
                name = "next"
            if name not in slopes:
                slopes[name] = self.elasticity(known, name, year)
            return _normal_price(known[known.index < month], month) + slopes[name] * crop_gap

        now_gap = last - by_supply(cut)
        end = ym(year + 1, OLD_LAST[self.item]) if harvested else ym(year, 12)
        rows = []
        for month in pd.period_range(cut + 1, end, freq="M"):
            name = crop_season(self.item, month, year)
            supply_only = by_supply(month)
            h = (month - cut).n
            if name == "old" or (self.item == "garlic" and harvested):
                value = last
            elif name == "next":  # 11월부터는 현재 가격이 더 잘 맞는다
                value = (last + supply_only) / 2 if cut < ym(year, 11) else last
            else:
                value = supply_only + CARRY[self.item] ** h * now_gap
            rows.append({"item": self.item, "market": self.market, "target_year": year, "cut": cut,
                         "month": month, "h": h, "season": name, "log_price": value,
                         "supply_only": supply_only, "now_gap": now_gap, "log_current": last,
                         "log_normal": _normal_price(known, month)})
        return pd.DataFrame(rows)


def restart(df: pd.DataFrame, item: str, cut: pd.Period, now: float) -> pd.Series:
    """predict 결과를 cut 다음 달 가격이 now(로그)인 것으로 보고 한 달 뒤에서 다시 시작한다.

    생산량은 predict에 쓴 것을 그대로 쓴다. 7월 중순에 7월 말 발표를 미리 쓰지 않기 위해서다.
    """
    gap = now - df.supply_only[df.h == 1].iloc[0]
    out = df.supply_only + CARRY[item] ** (df.h - 1) * gap
    out = out.where(df.season != "next", (now + df.supply_only) / 2 if cut.month < 11 else now)
    keeps = (df.season == "old") | (df.h == 1)
    if item == "garlic" and PRODUCTION_KNOWN <= cut.month < 11:
        keeps |= True
    return out.where(~keeps, now)


def keep_near(df: pd.DataFrame, log_price: pd.Series, now: float) -> pd.Series:
    """가까운 달은 계산값 대신 현재 가격 now(로그)를 쓴다. NEAR에 있는 품목과 시장만 바뀐다.

    낮은값·높은값의 폭을 정하는 backtest에는 쓰지 않는다. 가까운 달의 작은 오차가 먼 달의 폭까지 좁히기 때문이다.
    """
    months = NEAR.get((df["item"].iloc[0], df.market.iloc[0]), 0)
    return log_price.where(df.h > months, now)


def first_cut(year: int) -> pd.Period:
    return ym(year - 1, 11)


def check_cut(year: int, cut: pd.Period) -> pd.Period:
    if not first_cut(year) <= cut <= ym(year, 11):
        raise ValueError(f"{year}년은 {first_cut(year)}부터 {ym(year, 11)}까지의 가격으로 예측합니다: {cut}")
    return cut


def backtest(panel: pd.DataFrame, last_year: int, cut: pd.Period | None = None) -> pd.DataFrame:
    """과거 각 해를 cut과 같은 철에 예측했다고 치고 실제 가격, 단순 방법 세 가지와 비교한다."""
    cut = cut or first_cut(last_year + 1)
    frames = []
    for item in ITEMS:
        for market in markets_of(panel, item):
            model = CropModel(panel, item, market)
            prices = model.prices
            scored = prices
            if market == BULB and "bulb_carried" in panel:  # 조사가 없던 달은 채점하지 않는다
                carried = panel[(panel["item"] == item) & panel.bulb_carried.eq(True)].month
                scored = prices.drop(carried, errors="ignore")
            for year in range(FIRST_BACKTEST_YEAR, last_year + 1):
                then = cut - 12 * (last_year + 1 - year)
                df = model.predict(year, then)
                known = prices[prices.index <= then]
                df["actual"] = np.exp(df.month.map(scored))
                df["model"] = np.exp(df.log_price)
                # 아직 모르는 달은 현재 가격으로 대신한다.
                df["same_month_last_year"] = np.exp(
                    [known.get(m - 12, known.iloc[-1]) for m in df.month])
                df["five_year_mean"] = np.exp(df.log_normal)
                df["current_price"] = np.exp(df.log_current)
                frames.append(df[["item", "market", "target_year", "month", "h", "season", "actual",
                                  *METHODS]])
    return pd.concat(frames, ignore_index=True).dropna(subset=["actual"])


METHODS = ("model", "same_month_last_year", "five_year_mean", "current_price")


def accuracy(tested: pd.DataFrame) -> pd.DataFrame:
    """방법별 평균 오차율(%). 전년 12월은 뺀다."""
    df = tested[tested.month.dt.year >= tested.target_year]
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


def forecast(panel: pd.DataFrame, year: int, tested: pd.DataFrame,
             cut: pd.Period | None = None,
             moves: dict[tuple[str, str], float] | None = None,
             running: dict[tuple[str, str], float] | None = None) -> pd.DataFrame:
    """중간값과 낮은값·높은값(원/kg, 10원 단위).

    moves는 (품목, 시장)별로 cut 다음 달의 최근 가격이 cut보다 오른 정도(로그). 있으면 그 가격에서 출발한다.
    running은 cut 다음 달의 평균 어림(로그, weekly.month_so_far). 있으면 그 달 값만 이것으로 바꾼다.
    """
    cut = cut or first_cut(year)
    spread = _spread(tested)
    frames = []
    for item in ITEMS:
        for market in markets_of(panel, item):
            part = CropModel(panel, item, market).predict(year, cut)
            now = part.log_current.iloc[0]
            move = (moves or {}).get((item, market))
            if move is not None:
                now += move
                part["log_price"] = restart(part, item, cut, now)
            part["log_price"] = keep_near(part, part.log_price, now)
            if (item, market) in (running or {}):
                part.loc[part.h == 1, "log_price"] = running[item, market]
            frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    width = np.array([spread[key] for key in zip(df["item"], df.market, df.season)])
    for column, shift in (("mid", 0), ("low", -width), ("high", width)):
        df[column] = (np.exp(df.log_price + shift) / 10).round().astype(int) * 10
    return df[["item", "market", "month", "season", "mid", "low", "high"]]


def reasons(panel: pd.DataFrame, year: int, cut: pd.Period | None = None) -> pd.DataFrame:
    """화면에 보여 줄 오를/내릴 이유. in_price가 False인 것은 예측 가격에 들어가지 않는다."""
    cut = cut or first_cut(year)
    rows = []
    for item in ITEMS:
        supply = Supply.from_panel(panel, item)
        harvested = cut >= ym(year, PRODUCTION_KNOWN)
        gap = supply.actual_gap(year) if harvested else supply.expected_gap(year)
        krei = krei_december().set_index(["item", "target_year"]).loc[(item, year)]
        d = panel[panel["item"] == item].set_index("month")
        forms = d[[c for c in d if c.startswith("import_") and c.endswith("_t")]]
        volume = forms.sum(axis=1, min_count=1).rolling(3).sum()
        # 수입 통계가 가격보다 늦게 나오면 나온 달까지로 비교한다.
        at = volume[volume.index <= cut].last_valid_index()
        usual = np.mean([volume[at - 12 * k] for k in range(1, NORMAL_YEARS + 1)])
        for name, change, in_price in (
                ("생산량(최근 5년 평균 대비)" if harvested else "예상 생산량(최근 5년 평균 대비)",
                 (np.exp(gap) - 1) * 100, True),
                ("전년 11월 말 재고(1년 전 대비)", krei.stock_yoy_pct, False),
                ("최근 3개월 수입량(최근 5년 같은 때 대비)", (volume[at] / usual - 1) * 100, False)):
            direction = "비슷" if abs(change) < 3 else "내릴 이유" if change > 0 else "오를 이유"
            rows.append({"item": item, "reason": name, "change_pct": round(float(change), 1),
                         "direction": direction, "in_price": in_price})
    return pd.DataFrame(rows)
