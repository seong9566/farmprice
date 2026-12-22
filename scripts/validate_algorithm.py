"""예측 알고리즘 설계안을 과거 자료로 시험한다. 설명은 docs/algorithm-design.md.

    python scripts/validate_algorithm.py --data-dir data --out data/processed/algorithm

각 예측은 그 시점까지 나온 가격과 발표만 쓴다. 결과로 crop_accuracy, crop_factors,
livestock_accuracy, livestock_factors, livestock_events, storage_rule, storage_yearly csv를 만든다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model.panel import build_panel, krei_december, load_raw

FIRST_YEAR = 2017  # 여기부터 채점한다. 2013~2016년은 보정값과 오차 폭을 배우는 데만 쓴다.
TRAIN_FROM = 2013
SPLIT = 2021  # 앞 기간(~2021)에서 고른 규칙이 뒤 기간(2022~)에도 통하는지 본다.
FACTOR_MIN_YEARS = 5
OLD_LAST = {"onion": 3, "garlic": 5}  # 저장분이 팔리는 마지막 달
CARRY = {"onion": 0.8, "garlic": 0.9}  # 현재 가격과 계산값의 차이가 한 달 뒤 남는 비율
PRODUCTION_KNOWN = 7  # 생산량은 7월에 발표되므로 7월 가격까지 아는 예측부터 쓴다
LOSS = {"onion": 0.028, "garlic": 0.017}  # 한 달 저장 손실률
FARM_SHARE = {"onion": 0.7, "garlic": 0.5}  # 농가 받는 값 / 도매가 (가정)
STORE_COST = 10  # 원/kg/월 (가정)


def ym(year: int, month: int) -> pd.Period:
    return pd.Period(year=year, month=month, freq="M")


def pct_error(pred, actual):
    return (np.exp(pred - actual) - 1).abs() * 100


# ---------------------------------------------------------------- 양파·마늘

def normal(known: pd.Series, month: pd.Period, years: int = 5) -> float:
    """이미 아는 가격 중 같은 달의 가장 최근 다섯 해 평균(로그)."""
    past = [known[month - 12 * k] for k in range(1, years + 2) if month - 12 * k in known.index]
    return float(np.mean(past[:years])) if len(past) >= fc.MIN_NORMAL_YEARS else np.nan


def crop_season(item: str, month: pd.Period, crop_year: int) -> str:
    if month.year > crop_year:
        return "next"
    return fc.season(item, month.month)


class Crop:
    def __init__(self, panel: pd.DataFrame, item: str, market: str):
        self.item, self.market = item, market
        self.prices = fc._log_prices(panel, item, market)
        self.supply = fc.Supply.from_panel(panel, item)

    def elasticity(self, known: pd.Series, season: str, year: int) -> float:
        x, y = [], []
        for month, price in known.items():
            in_old = month.month <= OLD_LAST[self.item]
            if season in ("old", "next"):
                if not in_old:
                    continue
                crop_year = month.year - 1
            else:
                if in_old or fc.season(self.item, month.month) != season or month.year >= year:
                    continue
                crop_year = month.year
            base = normal(known[known.index < month], month)
            if np.isnan(base) or crop_year < TRAIN_FROM:
                continue
            x.append(self.supply.actual_gap(crop_year))
            y.append(price - base)
        x, y = np.array(x), np.array(y)
        return min(0.0, float(x @ y / (x @ x))) if len(x) else 0.0

    def announced_gap(self, year: int) -> float:
        """4월에 발표되는 통계 재배면적과 12월호 면적을 반씩 섞은 예상 생산량(평균 대비, 로그)."""
        area = self.supply.production[year] / self.supply.crop_yield[year]
        by_area = (np.log(area) + self.supply._normal(self.supply.crop_yield, year)
                   - self.supply._normal(self.supply.production, year))
        return (self.supply.expected_gap(year) + float(by_area)) / 2

    def predict(self, year: int, cut: pd.Period, use_april_area: bool = False) -> pd.DataFrame:
        """cut 달 가격까지 아는 시점에서 year년산의 남은 달을 예측한다."""
        known = self.prices[self.prices.index <= cut]
        last = known.iloc[-1]
        harvested = cut >= ym(year, PRODUCTION_KNOWN)
        gap = self.supply.actual_gap(year) if harvested else self.supply.expected_gap(year)
        if use_april_area and not harvested and cut >= ym(year, 4):
            gap = self.announced_gap(year)
        slopes: dict[str, float] = {}

        def by_supply(month: pd.Period, value: float) -> float:
            season = crop_season(self.item, month, year)
            season = "next" if season == "old" else season
            if season not in slopes:
                slopes[season] = self.elasticity(known, season, year)
            return normal(known[known.index < month], month) + slopes[season] * value

        def crop_gap(month: pd.Period) -> float:
            old = month.year < year or (
                month.year == year and month.month <= OLD_LAST[self.item])
            return self.supply.actual_gap(year - 1) if old else gap

        now_gap = by_supply(cut, crop_gap(cut))
        end = ym(year + 1, OLD_LAST[self.item]) if cut.year >= year and harvested else ym(year, 12)
        rows = []
        for month in pd.period_range(max(cut + 1, ym(year, 1)), end, freq="M"):
            season = crop_season(self.item, month, year)
            supply_only = by_supply(month, crop_gap(month))
            h = (month - cut).n
            if season == "old" or (self.item == "garlic" and harvested):
                value = last  # 햇마늘 생산량이 나온 뒤에는 현재 가격이 계산값보다 잘 맞았다
            elif season == "next":  # 저장분: 10월까지는 현재 가격과 계산값의 가운데, 그 뒤는 현재 가격
                value = (last + supply_only) / 2 if cut < ym(year, 11) else last
            else:
                value = supply_only + CARRY[self.item] ** h * (last - now_gap)
            rows.append({
                "item": self.item, "market": self.market, "crop_year": year, "cut": cut, "h": h,
                "month": month, "season": season, "actual": self.prices.get(month, np.nan),
                "design": value, "supply_only": supply_only, "current_price": last,
                "five_year_mean": normal(known, month)})
        return pd.DataFrame(rows)


ORIGINS = {"12월": (-1, 11), "5월": (0, 4), "6월": (0, 5), "8월": (0, 7)}


def crop_backtest(panel: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for item in fc.ITEMS:
        for market in fc.MARKETS:
            crop = Crop(panel, item, market)
            for year in range(TRAIN_FROM + 1, 2027):
                first = crop.predict(year, ym(year - 1, 11)).set_index("month")
                for name, (shift, month) in ORIGINS.items():
                    df = crop.predict(year, ym(year + shift, month))
                    # 지금 모델: 12월에 한 번 계산하고 그대로 둔 값(저장분 달은 11월 가격)
                    df["model_now"] = df.month.map(
                        first.supply_only.where(first.season != "old", first.current_price))
                    df["with_april_area"] = crop.predict(year, ym(year + shift, month), True).design
                    frames.append(df.assign(origin=name))
    return pd.concat(frames, ignore_index=True)


def crop_accuracy(tested: pd.DataFrame) -> pd.DataFrame:
    df = tested[(tested.crop_year >= FIRST_YEAR) & (tested.season != "next")]
    df = df.dropna(subset=["actual"])
    methods = ["design", "with_april_area", "model_now", "current_price", "five_year_mean"]
    out = df[["item", "market", "origin", "crop_year", "month"]].copy()
    for m in methods:
        out[m] = pct_error(df[m], df.actual)
    out["period"] = np.where(out.crop_year <= SPLIT, f"~{SPLIT}", f"{SPLIT + 1}~")
    harvest = out[out.month.dt.month >= 8].assign(period="8~12월만")
    out = pd.concat([out.assign(period="all"), out, harvest])
    return out.groupby(["item", "market", "origin", "period"], sort=False)[methods].mean().round(1).reset_index()


def crop_factor_values(panel: pd.DataFrame, item: str) -> pd.Series:
    d = panel[panel["item"] == item].set_index("month")
    volume = d[[c for c in d if c.startswith("import_") and c.endswith("_t")]].sum(axis=1)
    volume = np.log(volume.rolling(3).sum() + 50)
    unit = np.log(d.import_fresh_usd_kg.ffill().rolling(3).mean())
    stock = krei_december().query("item == @item").set_index("target_year").stock_yoy_pct

    def vs_normal(s, cut):
        past = [s.get(cut - 12 * k, np.nan) for k in range(1, 6)]
        return s[cut] - np.nanmean(past)

    values = {}
    for year in range(TRAIN_FROM + 1, 2027):
        for origin, (shift, month) in ORIGINS.items():
            cut = ym(year + shift, month)
            values[year, origin, "수입량"] = vs_normal(volume, cut)
            values[year, origin, "수입단가"] = vs_normal(unit, cut)
            if origin == "12월":
                values[year, origin, "11월 재고"] = stock.get(year, np.nan)
            if origin in ("5월", "6월"):
                winter = [ym(year - 1, 12), ym(year, 1), ym(year, 2)]
                spring = [ym(year, 3), ym(year, 4)]
                values[year, origin, "겨울 기온"] = d.temp_avg_c[winter].mean()
                values[year, origin, "봄 기온"] = d.temp_avg_c[spring].mean()
                values[year, origin, "봄 비"] = d.rain_mm[spring].mean()
                values[year, origin, "봄 햇빛"] = d.sunshine_h[spring].mean()
            if origin == "6월":
                values[year, origin, "5월 기온"] = d.temp_avg_c[ym(year, 5)]
                values[year, origin, "5월 비"] = d.rain_mm[ym(year, 5)]
    return pd.Series(values)


def corrected(train: pd.DataFrame, test: pd.DataFrame, x: str, base: str, shrink: float):
    """남은 오차를 요인 하나로 설명해 보정한다. 자료가 적어 계수를 0쪽으로 줄인다."""
    mu, sd = train[x].mean(), train[x].std()
    z = (train[x] - mu) / sd
    slope = (z * (train.actual - train[base])).sum() / ((z * z).sum() + shrink)
    return test[base] + slope * np.clip((test[x] - mu) / sd, -2, 2)


def score_factor(df: pd.DataFrame, x: str, base: str, year: str, shrink: float, train_for) -> dict:
    """과거만 배운 경우(past)와 그해만 빼고 모두 배운 경우(others)의 오차 변화(%p)."""
    z = (df[x] - df[x].mean()) / df[x].std()
    out = {"direction": np.sign((z * (df.actual - df[base])).sum())}  # +면 요인이 클 때 가격도 높았음
    for mode in ("past", "others"):
        parts = []
        for y in sorted(df[year].unique()):
            test = df[df[year] == y]
            train = train_for(df, test) if mode == "past" else df[df[year] != y]
            if train[year].nunique() < FACTOR_MIN_YEARS:
                continue
            parts.append(test.assign(p=corrected(train, test, x, base, shrink)))
        if not parts:
            continue
        done = pd.concat(parts)
        change = pct_error(done.p, done.actual) - pct_error(done[base], done.actual)
        yearly = change.groupby(done[year]).mean()
        out |= {f"{mode}_change": change.mean(), f"{mode}_years_better": int((yearly < 0).sum()),
                f"{mode}_years": len(yearly)}
    return out


def crop_factors(panel: pd.DataFrame, tested: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tested = tested.dropna(subset=["actual", "design"])
    for item in fc.ITEMS:
        values = crop_factor_values(panel, item)
        for (market, origin), group in tested[tested["item"] == item].groupby(["market", "origin"], sort=False):
            for name in values.xs(origin, level=1).index.get_level_values(1).unique():
                x = values.xs((origin, name), level=(1, 2))
                results = []
                for season, part in group.groupby("season"):
                    part = part.assign(x=part.crop_year.map(x)).dropna(subset=["x"])
                    months = part.groupby("crop_year").size().mean()
                    r = score_factor(part, "x", "design", "crop_year", 4 * months,
                                     lambda d, t: d[d.crop_year < t.crop_year.iloc[0]])
                    if "past_change" in r:
                        results.append((len(part), r))
                weight = sum(n for n, _ in results)
                rows.append({"item": item, "market": market, "origin": origin, "factor": name} | {
                    k: sum(n * r[k] for n, r in results) / weight for k in ("direction", "past_change", "others_change")})
    return pd.DataFrame(rows).round(2)


# ---------------------------------------------------------------- 보관·판매

def storage(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """7월 도매가에 팔 수 있는 농가가 8월 초 예측만 보고 정했다면 얼마를 더 받았는지."""
    yearly = []
    for item in fc.ITEMS:
        crop = Crop(panel, item, "wholesale")
        runs = {y: crop.predict(y, ym(y, 7)) for y in range(TRAIN_FROM, 2026)}

        def net(log_price, months):
            return (np.exp(log_price) * FARM_SHARE[item] * (1 - LOSS[item]) ** months
                    - STORE_COST * months)

        for year in range(FIRST_YEAR, 2026):
            df = runs[year]
            now = net(df.current_price.iloc[0], 0)
            planned = net(df.design, df.h)
            best = planned.idxmax()
            h = df.h[best]
            past = pd.concat([runs[y] for y in range(TRAIN_FROM, year)])
            errors = (past.actual - past.design)[past.h == h].dropna()
            chance = float(np.mean(net(df.design[best] + errors, h) > now))
            real = net(df.actual, df.h) / now - 1
            row = {"item": item, "crop_year": year, "month": str(df.month[best]), "chance": chance,
                   "expected": planned[best] / now - 1, "모두 1월까지 보관": real[df.month == ym(year + 1, 1)].iloc[0],
                   "세 번 나눠 팔기": (real[df.h.isin([3, 6])].sum()) / 3, "가장 좋았던 달": max(0.0, real.max())}
            for limit in (0.6, 0.7, 0.8):
                row[f"확률 {limit:.0%} 이상이면 보관"] = real[best] if chance >= limit else 0.0
            yearly.append(row)
    yearly = pd.DataFrame(yearly)
    rules = [c for c in yearly if "보관" in c or "팔기" in c or "좋았던" in c]
    long = yearly.melt(["item"], rules, "rule", "gain")
    summary = long.groupby(["item", "rule"], sort=False).gain.agg(
        average="mean", worst="min", losing_years=lambda s: int((s < -0.005).sum())).reset_index()
    return summary.round(3), yearly.round(3)


# ---------------------------------------------------------------- 한우·돼지

RETAIL_CUT = {"beef": ("등심", "1등급"), "pork": ("삼겹살", "00")}
HEAD_ITEMS = {"beef": ("한우:마리수", "한우:마릿수", "한우:가구수", "한우:농장수"),
              "pork": ("돼지:마리수", "마릿수", "돼지:가구수", "농장수")}
SEASON_WEIGHT = {"beef": 0.5, "pork": 1.0}
HORIZONS = (1, 3, 6, 12)


def number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def quarterly(raw: pd.DataFrame, old_name: str, new_name: str) -> pd.Series:
    """2017년에 조사 방식이 바뀌어, 겹치는 분기의 평균 비율로 옛 통계를 새 통계에 맞춘다."""
    raw = raw[raw.C1 == "00"].assign(v=number(raw.DT))
    old = raw[(raw.TBL_ID == "DT_1EO099") & (raw.ITM_NM == old_name)].set_index("PRD_DE").v
    new = raw[(raw.TBL_ID != "DT_1EO099") & (raw.ITM_NM == new_name)].set_index("PRD_DE").v
    both = old.index.intersection(new.index)
    out = pd.concat([old[~old.index.isin(new.index)] * (new[both] / old[both]).mean(), new])
    out.index = [ym(int(q[:4]), int(q[4:]) * 3) for q in out.index]
    return np.log(out[out > 0].sort_index())


def livestock(data_dir: Path, item: str) -> dict[str, pd.Series]:
    a = load_raw(data_dir, "ekape_auction", item)
    a = a[a.gradeNm == "등외제외"].assign(p=number(a.CTotAmt), n=number(a.CTotCnt), m=a.auctYmd.str[:6])
    a = a[(a.p > 0) & (a.n > 0)]
    a = a.assign(v=a.p * a.n).groupby("m")[["v", "n"]].sum()
    wholesale = a.v / a.n
    wholesale.index = pd.PeriodIndex(wholesale.index, freq="M")
    c = load_raw(data_dir, "ekape_consumer", item)
    cut, grade = RETAIL_CUT[item]
    c = c[(c.itemNm == cut) & (c.grdNm == grade)]
    retail = pd.Series(number(c.ntslPrc).values, index=pd.PeriodIndex(c.standYm, freq="M")).sort_index()
    k = load_raw(data_dir, "kosis_area", item)
    old_head, new_head, old_farm, new_farm = HEAD_ITEMS[item]
    t = load_raw(data_dir, "customs_trade", item)
    t = t.assign(m=pd.PeriodIndex(t.year.str.replace(".", "-"), freq="M"), kg=number(t.impWgt), usd=number(t.impDlr))
    t = t.groupby("m")[["kg", "usd"]].sum()
    return {"wholesale": np.log(wholesale), "retail": np.log(retail), "head": quarterly(k, old_head, new_head),
            "farms": quarterly(k, old_farm, new_farm), "volume": np.log(t.kg), "unit": np.log(t.usd / t.kg)}


def seasonal(known: pd.Series) -> pd.Series:
    """최근 약 5년 동안 달마다 12개월 평균보다 얼마나 높거나 낮았는지(로그)."""
    level = known.rolling(12).mean().shift(-6)
    d = (known - level).dropna().iloc[-60:]
    s = d.groupby(d.index.month).mean()
    return s - s.mean()


def livestock_backtest(data: dict, item: str, market: str) -> pd.DataFrame:
    prices, rows = data[market], []
    for cut in prices.index[35:]:
        known = prices[prices.index <= cut]
        s, last = seasonal(known), known.iloc[-1]
        # 분기 통계는 분기가 끝나고 한두 달 뒤 발표, 수입 통계는 다음 달 중순 발표
        x = {}
        for key, label in (("head", "마릿수"), ("farms", "농장 수")):
            q = data[key][data[key].index <= cut - 2]
            for years in (1, 2):
                x[f"{label} {years}년 변화"] = q.iloc[-1] - data[key].get(q.index[-1] - 12 * years, np.nan)
        for key, label in (("volume", "수입량"), ("unit", "수입단가")):
            v = data[key]
            x[f"{label} 1년 변화"] = v[cut - 12:cut - 1].mean() - v[cut - 24:cut - 13].mean()
        for h in HORIZONS:
            m = cut + h
            move = s[m.month] - s[cut.month]
            rows.append({"cut": cut, "h": h, "month": m, "year": m.year, "actual": prices.get(m, np.nan),
                         "design": last + SEASON_WEIGHT[item] * move, "current_price": last,
                         "last_year": known.get(m - 12, np.nan), "five_year_mean": normal(known, m)} | x)
    return pd.DataFrame(rows).dropna(subset=["actual"]).assign(item=item, market=market)


def livestock_factors(tested: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (item, market, h), df in tested[tested.h > 1].groupby(["item", "market", "h"], sort=False):
        for x in [c for c in df if c.endswith("변화")]:
            r = score_factor(df.dropna(subset=[x]), x, "design", "year", 24,
                             lambda d, t: d[d.month <= t.cut.min()])
            rows.append({"item": item, "market": market, "h": h, "factor": x} | r)
    return pd.DataFrame(rows).round(2)


EVENTS = [  # (품목, 시작 달, 이름). data/events/events.csv에서 고름
    ("pork", "2014-12", "국내 구제역"), ("beef", "2014-12", "국내 구제역"),
    ("pork", "2018-08", "중국 아프리카돼지열병"), ("beef", "2019-01", "국내 구제역"),
    ("pork", "2019-01", "국내 구제역"), ("pork", "2019-09", "국내 첫 아프리카돼지열병"),
    ("pork", "2020-09", "독일산 수입 금지"), ("pork", "2022-07", "돼지고기 할당관세"),
    ("beef", "2022-07", "소고기 할당관세"), ("beef", "2023-05", "국내 구제역"),
    ("beef", "2023-10", "국내 첫 럼피스킨"), ("beef", "2025-03", "국내 구제역"),
    ("pork", "2025-03", "국내 구제역"), ("pork", "2025-12", "스페인 아프리카돼지열병"),
]


def livestock_events(tested: pd.DataFrame) -> pd.DataFrame:
    """사건 직전 달까지의 가격으로 한 예측이 평소 오차 범위(80%)를 벗어났는지."""
    rows = []
    for item, start, name in EVENTS:
        df = tested[(tested["item"] == item) & (tested.market == "retail")]
        for h in (1, 3, 6):
            part = df[df.h == h]
            usual = (part.actual - part.design).abs().quantile(0.8)
            hit = part[part.cut == pd.Period(start, freq="M") - 1]
            if hit.empty:
                continue
            error = float((hit.actual - hit.design).iloc[0])
            rows.append({"item": item, "start": start, "event": name, "h": h,
                         "actual_vs_forecast_pct": (np.exp(error) - 1) * 100,
                         "usual_range_pct": (np.exp(usual) - 1) * 100, "outside": abs(error) > usual})
    return pd.DataFrame(rows).round(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = build_panel(args.data_dir)
    crops = crop_backtest(panel)
    rule, yearly = storage(panel)
    animals = []
    for item in ("beef", "pork"):
        data = livestock(args.data_dir, item)
        animals += [livestock_backtest(data, item, m) for m in ("retail", "wholesale")]
    animals = pd.concat(animals, ignore_index=True)
    methods = ["design", "current_price", "last_year", "five_year_mean"]
    errors = animals[["item", "market", "h"]].join(
        animals[methods].apply(lambda s: pct_error(s, animals.actual)))
    results = {
        "crop_accuracy": crop_accuracy(crops), "crop_factors": crop_factors(panel, crops),
        "storage_rule": rule, "storage_yearly": yearly,
        "livestock_accuracy": errors.groupby(["item", "market", "h"], sort=False)[methods].mean().round(1)
        .join(errors.groupby(["item", "market", "h"]).size().rename("n")).reset_index(),
        "livestock_factors": livestock_factors(animals), "livestock_events": livestock_events(animals),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(args.out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string()}")


if __name__ == "__main__":
    main()
