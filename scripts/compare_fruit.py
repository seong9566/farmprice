"""사과·배 도매가 예측 방식을 과거 자료로 시험한다. 규칙은 docs/fruit.md.

    python scripts/compare_fruit.py --data-dir data --out data/processed/fruit

가격은 세 가지다: wholesale·retail은 aT 조사 중도매가·소매가(raw/monthly_price), auction은 가락시장 경락가
(events/fruit_price.csv). events/fruit_supply.csv에는 재배면적·생산량·월보 전망이 있다.
각 예측은 그 시점까지 나온 가격과 발표만 쓴다. 모든 가격은 로그로 다룬다.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model.forecast import _normal_price, ym
from farmprice.model.panel import _city_mean, load_raw

ITEMS = ("apple", "pear")
MARKETS = ("wholesale", "retail", "auction")
OLD_LAST = 7  # 전년도 저장분이 팔리는 마지막 달. 8월부터 햇과일이다.
# aT 조사에서 달마다 쓰는 품종. 나머지 달은 후지·신고다.
AT_VARIETY = {"apple": {8: "쓰가루(아오리)", 9: "홍로", 10: "홍로"}, "pear": {8: "원황"}}
AT_MAIN = {"apple": "후지", "pear": "신고"}
AT_KIND = {"wholesale": ("중도매", "kg"), "retail": ("소매", "개")}
SELECT, CONFIRM = (2017, 2021), (2022, 2026)
FIRST_YEAR = 2013  # 2013~2016년은 오차 폭을 배우는 데만 쓴다
STAGES = {"1~3개월": (1, 3), "4~6개월": (4, 6), "7개월 이상": (7, 99)}
KEY = ["item", "market"]
SIMPLE = ("current", "last_year", "five_year_mean")
BASE = "onion_rule"
METHODS = (*SIMPLE, "mean_now_5y", "season_full", "season_half", "supply_calc", BASE, "garlic_rule",
           "season_supply", "season_fade")


def load_prices(data_dir: Path, item: str, market: str) -> pd.Series:
    """월별 상품 가격. 도매·경락은 원/kg, 소매는 원/개다."""
    if market == "auction":
        price = pd.read_csv(data_dir / "events" / "fruit_price.csv").query("item == @item")
        return price.krw_per_kg.astype(float).set_axis(pd.PeriodIndex(price.month, freq="M")).sort_index()
    raw = load_raw(data_dir, "monthly_price", item)
    month = pd.Series(pd.PeriodIndex(raw.exmn_ym, freq="M"), index=raw.index)
    variety = month.dt.month.map(AT_VARIETY[item]).fillna(AT_MAIN[item])
    kind, unit = AT_KIND[market]
    df = raw.assign(month=month, kg=raw.pmm_avgprc.astype(float) / raw.unit_sz.astype(float))
    df = df[(df.se_nm == kind) & (df.unit == unit) & (df.grd_nm == "상품") & (df.vrty_nm == variety) & (df.kg > 0)]
    return _city_mean(df).dropna().sort_index()


class Fruit:
    def __init__(self, data_dir: Path, item: str, market: str):
        self.item, self.market = item, market
        self.prices = np.log(load_prices(data_dir, item, market))
        self.supply = pd.read_csv(data_dir / "events" / "fruit_supply.csv").query("item == @item").set_index("year")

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
        if now <= ym(year, 1) and np.isnan(past.production_kt.get(year - 1, np.nan)):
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
            rows.append({"item": self.item, "market": self.market, "year": year, "cut": cut, "month": m, "h": h, "stored": stored,
                         "actual": self.prices.get(m, np.nan), **{k: values[k] for k in methods}})
        return pd.DataFrame(rows)


def backtest(fruits: dict[tuple[str, str], Fruit]) -> pd.DataFrame:
    """전년 12월 초(11월 가격까지)부터 그해 11월 초까지 매달 예측한다."""
    frames = [f.predict(year, cut) for f in fruits.values() for year in range(FIRST_YEAR, CONFIRM[1] + 1)
              for cut in pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M")]
    return pd.concat(frames, ignore_index=True).dropna(subset=["actual"])


def errors(tested: pd.DataFrame) -> pd.DataFrame:
    out = tested[["item", "market", "year", "cut", "month", "h", "stored"]].copy()
    for m in METHODS:
        out[m] = (np.exp(tested[m] - tested.actual) - 1).abs() * 100
    out["stage"] = [next(k for k, (a, b) in STAGES.items() if a <= h <= b) for h in out.h]
    return out[(out.year >= SELECT[0]) & (out.month.dt.year == out.year)]


def staged(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """1~3, 4~6, 7개월 이상의 평균을 똑같은 비중으로 평균한 오차율(%)."""
    return err.groupby([*by, "stage"])[list(METHODS)].mean().groupby(level=by).mean()


def choose(err: pd.DataFrame) -> pd.DataFrame:
    err = err.assign(period=np.where(err.year <= SELECT[1], "select", "confirm"))
    total, yearly = staged(err, [*KEY, "period"]), staged(err, [*KEY, "year"])
    rows = []
    for item, market in product(ITEMS, MARKETS):
        s, c = total.loc[(item, market, "select")], total.loc[(item, market, "confirm")]
        y = yearly.loc[(item, market)].loc[CONFIRM[0]:]
        best = s.idxmin()
        changed = c[BASE] - c[best] >= 0.3 and (y[best] < y[BASE]).sum() >= 4
        final = best if changed else BASE
        simple = s[list(SIMPLE)].idxmin()
        rows.append({"item": item, "market": market, "challenger": best, "challenger_confirm": c[best], "base_confirm": c[BASE],
                     "better_years": int((y[best] < y[BASE]).sum()), "final": final, "final_select": s[final],
                     "final_confirm": c[final], "simple": simple, "simple_confirm": c[simple],
                     "beats_simple": bool(c[simple] - c[final] >= 0.3 and (y[final] < y[simple]).sum() >= 4),
                     "beats_simple_years": int((y[final] < y[simple]).sum())})
    return pd.DataFrame(rows)


def width(tested: pd.DataFrame, method: str, quantile: float = 0.8) -> pd.Series:
    """저장분·햇과일과 예측 거리별로 과거 예측의 quantile만큼이 들어오는 로그 오차 폭."""
    gap = (tested[method] - tested.actual).abs()
    return gap.groupby([tested.stored, tested.h > 3]).quantile(quantile)


def coverage(tested: pd.DataFrame, method: str, quantile: float = 0.8) -> float:
    """앞선 해로만 폭을 구했을 때 실제 가격이 들어온 비율(%)."""
    hits = []
    for year in range(SELECT[0], CONFIRM[1] + 1):
        w, d = width(tested[tested.year < year], method, quantile), tested[tested.year == year]
        limit = np.array([w[k] for k in zip(d.stored, d.h > 3)])
        hits.extend((d[method] - d.actual).abs().to_numpy() <= limit)
    return float(np.mean(hits) * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fruits = {k: Fruit(args.data_dir, *k) for k in product(ITEMS, MARKETS)}
    tested = backtest(fruits)
    err = errors(tested)
    period = np.where(err.year <= SELECT[1], "select", "confirm")
    tables = {"total": staged(err.assign(period=period), [*KEY, "period"]),
              "by_year": staged(err, [*KEY, "year"])}
    key = {"12월 초": 11, "8월 초": 7}
    moments = [err[err.cut.dt.month == m].assign(origin=k) for k, m in key.items()]
    tables["by_origin"] = (pd.concat(moments).assign(part=lambda d: np.where(d.stored, "저장분", "햇과일"))
                           .groupby([*KEY, "origin", "part"])[list(METHODS)].mean())
    chosen = choose(err)
    by_key = dict(list(tested.groupby(KEY)))
    chosen["coverage80"] = [coverage(by_key[r["item"], r.market], r.final) for _, r in chosen.iterrows()]
    frames = []
    for _, r in chosen.iterrows():
        t = by_key[r["item"], r.market]
        f = fruits[r["item"], r.market].predict(CONFIRM[1] + 1, ym(CONFIRM[1], 11))
        w = width(t, r["final"])
        shift = np.array([w[k] for k in zip(f.stored, f.h > 3)])
        for c, d in (("mid", 0), ("low", -shift), ("high", shift)):
            f[c] = (np.exp(f[r["final"]] + d) / 10).round().astype(int) * 10
        frames.append(f[["item", "market", "month", "stored", "mid", "low", "high"]])
    tables["forecast_2027"] = pd.concat(frames).set_index([*KEY, "month"])
    tables["chosen"] = chosen.set_index(KEY)
    for name, t in tables.items():
        t.round(2).to_csv(args.out / f"{name}.csv")
        print(f"\n## {name}\n{t.round(1).to_string()}")


if __name__ == "__main__":
    main()
