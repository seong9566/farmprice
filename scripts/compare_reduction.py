"""양파·통마늘·사과·배 도매가의 예측 오차를 더 줄일 방법을 시험한다. 규칙은 docs/error-reduction.md.

    python scripts/compare_reduction.py --data-dir data --out data/processed/comparison_reduction --model <Chronos-2 폴더>

모든 가격은 로그로 다룬다. 예측마다 그 시점까지 나온 가격과 발표만 쓴다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model.forecast import ym
from farmprice.model.panel import build_panel

ITEMS = ("onion", "bulb", "apple", "pear")
SELECT, CONFIRM = (2017, 2021), (2022, 2026)
FIRST_YEAR = 2013  # 2013~2016년은 debias가 배우는 데만 쓴다
FOOD_CPI = "소비자물가 식료품"
DEBIAS_YEARS = 5  # 배운 해가 이만큼일 때 치우침의 절반을 고친다
CANDIDATES = ("base", "season", "real", "trend", "debias", "ai", "ai_supply", "real_season", "blend_ai",
              "blend_ai_supply", "blend_rs_ai", "mean_all")
# 이 시험을 할 때의 방식. 사과는 시험 뒤에 first_season으로 바뀌었다.
FRUIT_BASE = {"apple": "onion_rule", "pear": "season_supply"}
FIRST = "first_season"  # 채점한 뒤에 더한 방식: 12월 초 예측에만 season, 나머지는 base


class Series:
    """품목 하나의 도매가와 지금 예측 방식."""

    def __init__(self, data_dir: Path, item: str):
        self.item, self.is_fruit = item, item in fr.ITEMS
        self.unsurveyed = pd.PeriodIndex([], freq="M")
        if self.is_fruit:
            self.model = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
            self.old_last = fr.OLD_LAST
        else:
            crop, market = ("garlic", fc.BULB) if item == "bulb" else (item, "wholesale")
            panel = build_panel(data_dir, weather=False)
            self.model = fc.CropModel(panel, crop, market)
            self.old_last = fc.OLD_LAST[crop]
            if item == "bulb":
                rows = panel[panel["item"] == crop]
                self.unsurveyed = pd.PeriodIndex(rows.month[rows.bulb_carried.eq(True)])
        self.prices = self.model.prices
        cpi = pd.read_csv(data_dir / "factors" / "demand.csv").query("factor == @FOOD_CPI")
        self.cpi = np.log(cpi.value.astype(float)).set_axis(pd.PeriodIndex(cpi.month, freq="M")).sort_index()

    def predict(self, year: int, cut: pd.Period, level: pd.Series | None = None) -> pd.DataFrame:
        """지금 방식. level(로그)을 주면 가격에서 빼고 계산한 뒤 되돌린다."""
        self.model.prices = self.prices if level is None else self.prices - level.reindex(self.prices.index)
        try:
            if self.is_fruit:
                method = FRUIT_BASE[self.item]
                df = self.model.predict(year, cut, methods=(method,)).rename(columns={method: "value"})
            else:
                df = self.model.predict(year, cut).rename(columns={"log_price": "value"})
                df["stored"] = df.season == "old"
        finally:
            self.model.prices = self.prices
        df = df[["month", "h", "stored", "value"]]
        return df if level is None else df.assign(value=df.value + df.month.map(level).to_numpy(float))

    def real_level(self, cut: pd.Period) -> pd.Series:
        """cut까지의 식료품 물가. 그 뒤는 cut 값 그대로로 본다."""
        months = pd.period_range(self.cpi.index[0], cut + 14, freq="M")
        return self.cpi[self.cpi.index <= cut].reindex(months).ffill()

    def trend_level(self, cut: pd.Period) -> pd.Series:
        """cut까지의 12개월 평균 가격이 오른 속도의 절반."""
        known = self.prices[self.prices.index <= cut]
        t = np.array([(m - cut).n for m in known.index], float)
        smooth = known.rolling(12).mean()
        use = smooth.notna().to_numpy()
        slope = np.polyfit(t[use], smooth[use], 1)[0]
        months = pd.period_range(known.index[0], cut + 14, freq="M")
        return pd.Series([slope / 2 * (m - cut).n for m in months], index=months)

    def seasonal(self, df: pd.DataFrame, cut: pd.Period, level: pd.Series | None = None) -> pd.Series:
        """저장분이 팔리는 달을 현재 가격 + 최근 5년 계절 변화로 바꾼다."""
        known = self.prices[self.prices.index <= cut]
        flat = known if level is None else known - level.reindex(known.index)
        normal = lambda m: fc._normal_price(flat[flat.index < m], m)  # noqa: E731
        now = normal(cut)
        moved = np.array([known.iloc[-1] + normal(m) - now for m in df.month])
        return df.value.where(~df.stored, moved)

    def supply_gap(self, month: pd.Period, cut: pd.Period) -> float:
        """그 달에 팔리는 작물의 생산량이 평소와 다른 정도. cut에 알 수 있던 값."""
        crop = month.year - (month.month <= self.old_last)
        try:
            if self.is_fruit:
                return self.model.gap(crop, cut)
            s = self.model.supply
            return s.actual_gap(crop) if cut >= ym(crop, fc.PRODUCTION_KNOWN) else s.expected_gap(crop)
        except (ValueError, KeyError):
            return np.nan


def cuts_of(year: int) -> pd.PeriodIndex:
    return pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M")


def rules(data_dir: Path, item: str, year: int) -> pd.DataFrame:
    s, frames = Series(data_dir, item), []
    for cut in cuts_of(year):
        try:
            df = s.predict(year, cut).rename(columns={"value": "base"})
        except (ValueError, KeyError):
            continue  # 초기 연도에는 생산 통계가 모자란 때가 있다
        level = s.real_level(cut)
        real = s.predict(year, cut, level)
        df["season"] = s.seasonal(df.assign(value=df.base), cut)
        df["real"] = real.value.to_numpy()
        df["real_season"] = s.seasonal(real, cut, level).to_numpy()
        df["trend"] = s.predict(year, cut, s.trend_level(cut)).value.to_numpy()
        frames.append(df.assign(item=item, year=year, cut=cut))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["actual"] = df.month.map(s.prices.drop(s.unsurveyed, errors="ignore")).astype(float)
    return df[df.month.dt.year == year].dropna(subset=["actual"])


def debias(df: pd.DataFrame) -> pd.Series:
    """cut까지 결과가 나온 예측에서, 같은 구간(저장분 여부, 석 달 넘는지)이 한쪽으로 틀린 만큼 뺀다."""
    out = df.base.copy()
    far = df.h > 3
    for (_, stored, is_far), d in df.groupby(["item", "stored", far]):
        error = d.base - d.actual
        for cut in d.cut.unique():
            past = d.month <= cut
            years = d.year[past].nunique()
            if years:
                row = d.index[d.cut == cut]
                out[row] -= error[past].mean() * years / (years + DEBIAS_YEARS)
    return out


def run_ai(data_dir: Path, model: str) -> pd.DataFrame:
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(model, device_map="cpu")
    steps, meta, plain, rich = 13, [], [], []
    for item in ITEMS:
        s = Series(data_dir, item)
        full = np.exp(s.prices.reindex(pd.period_range(s.prices.index[0], s.prices.index[-1], freq="M")))
        for cut in (c for y in range(SELECT[0], CONFIRM[1] + 1) for c in cuts_of(y)):
            y = full[full.index <= cut]
            ahead = pd.period_range(cut + 1, periods=steps, freq="M")
            gaps = lambda months: np.array([s.supply_gap(m, cut) for m in months], np.float32)  # noqa: E731
            target = y.to_numpy(np.float32)
            meta.append((item, cut, ahead))
            plain.append({"target": target})
            rich.append({"target": target, "past_covariates": {"gap": gaps(y.index)},
                         "future_covariates": {"gap": gaps(ahead)}})
    out = {}
    for name, inputs in (("ai", plain), ("ai_supply", rich)):
        # cross_learning을 켜면 한 묶음의 다른 시점(미래 가격)을 서로 본다.
        q, _ = pipe.predict_quantiles(inputs, prediction_length=steps, cross_learning=False, quantile_levels=[0.5])
        out[name] = [np.log(np.asarray(x)[0, :, 0]) for x in q]
    return pd.concat([pd.DataFrame({"item": i, "cut": c, "month": m, "ai": a, "ai_supply": b})
                      for (i, c, m), a, b in zip(meta, out["ai"], out["ai_supply"])], ignore_index=True)


def add_blends(df: pd.DataFrame) -> pd.DataFrame:
    mean = lambda *cols: df[list(cols)].mean(axis=1, skipna=False)  # noqa: E731
    return df.assign(blend_ai=mean("base", "ai"), blend_ai_supply=mean("base", "ai_supply"),
                     blend_rs_ai=mean("real_season", "ai_supply"),
                     mean_all=mean("base", "season", "real", "debias", "ai", "ai_supply"))


def staged(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """1~3, 4~6, 7개월 이상의 평균을 똑같은 비중으로 평균한 오차율(%)."""
    return err.groupby([*by, "stage"])[[*CANDIDATES, FIRST]].mean().groupby(level=by).mean()


def choose(err: pd.DataFrame) -> pd.DataFrame:
    total, yearly = staged(err, ["item", "period"]), staged(err, ["item", "year"])
    december = err[err.cut.dt.month == 11].groupby(["item", "period"])[list(CANDIDATES)].mean()
    rows = []
    for item in ITEMS:
        s, c, d = total.loc[(item, "select")], total.loc[(item, "confirm")], december.loc[(item, "confirm")]
        y = yearly.loc[item].loc[CONFIRM[0]:]
        best = s[list(CANDIDATES)].idxmin()
        wins = int((y[best] < y.base).sum())
        rows.append({"item": item, "challenger": best, "select_base": s.base, "select": s[best],
                     "confirm_base": c.base, "confirm": c[best], "better_years": wins,
                     "december_base": d.base, "december": d[best],
                     "pass": bool(c.base - c[best] >= 0.3 and wins >= 4 and d[best] <= d.base)})
    return pd.DataFrame(rows)


def choose_december(err: pd.DataFrame) -> pd.DataFrame:
    """12월 초 예측만 따로 고른다. 채점한 뒤에 더한 시험이고 통과 기준은 같다."""
    d = err[err.cut.dt.month == 11]
    total = d.groupby(["item", "period"])[list(CANDIDATES)].mean()
    yearly = d.groupby(["item", "year"])[list(CANDIDATES)].mean()
    rows = []
    for item in ITEMS:
        s, c, y = total.loc[(item, "select")], total.loc[(item, "confirm")], yearly.loc[item].loc[CONFIRM[0]:]
        best = s.idxmin()
        wins = int((y[best] < y.base).sum())
        rows.append({"item": item, "challenger": best, "select_base": s.base, "select": s[best],
                     "confirm_base": c.base, "confirm": c[best], "better_years": wins,
                     "pass": bool(c.base - c[best] >= 0.3 and wins >= 4)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Chronos-2 폴더")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = list(product(ITEMS, range(FIRST_YEAR, CONFIRM[1] + 1)))
    with ProcessPoolExecutor(args.jobs) as pool:
        parts = list(pool.map(rules, [args.data_dir] * len(jobs), *zip(*jobs)))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df["debias"] = debias(df)
    df = df[df.year >= SELECT[0]].merge(run_ai(args.data_dir, args.model), on=["item", "cut", "month"],
                                        how="left", validate="one_to_one")
    df = add_blends(df)
    df[FIRST] = df.season.where(df.cut.dt.month == 11, df.base)
    if df[list(CANDIDATES)].isna().any().any():
        raise SystemExit(f"빈 예측이 있습니다:\n{df[list(CANDIDATES)].isna().sum()}")
    df.assign(cut=df.cut.astype(str), month=df.month.astype(str)).to_csv(args.out / "predictions.csv", index=False,
                                                                         float_format="%.4f")
    err = df[["item", "year", "cut", "month", "h", "stored"]].copy()
    for c in (*CANDIDATES, FIRST):
        err[c] = (np.exp(df[c] - df.actual) - 1).abs() * 100
    err["stage"] = pd.cut(err.h, [0, 3, 6, 99], labels=["1~3", "4~6", "7~"]).astype(str)
    err["period"] = np.where(err.year <= SELECT[1], "select", "confirm")
    december = err[err.cut.dt.month == 11]
    tables = {"total": staged(err, ["item", "period"]), "by_year": staged(err, ["item", "year"]),
              "december": december.groupby(["item", "period"])[[*CANDIDATES, FIRST]].mean(),
              "december_by_year": december.groupby(["item", "year"])[[*CANDIDATES, FIRST]].mean(),
              "by_lead": err.groupby(["item", "h"])[[*CANDIDATES, FIRST]].mean(),
              "chosen": choose(err).set_index("item"),
              "chosen_december": choose_december(err).set_index("item")}
    for name, t in tables.items():
        t.round(2).to_csv(args.out / f"{name}.csv")
        if name in ("total", "december", "chosen", "chosen_december"):
            print(f"\n## {name}\n{t.round(1).T.to_string()}")


if __name__ == "__main__":
    main()
