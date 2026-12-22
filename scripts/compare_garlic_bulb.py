"""통마늘(난지형 피마늘) 도매가 예측 방법 비교.

규칙과 자료 설명은 docs/garlic-bulb.md에 있다.

    python scripts/compare_garlic_bulb.py --data-dir data --out data/processed/garlic_bulb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model.forecast import CropModel, ym
from farmprice.model.panel import _city_mean, _num, build_panel, load_raw

METHODS = {
    "design": "깐마늘과 같은 규칙을 통마늘 가격에 적용",
    "carry": "현재 가격 유지",
    "mean5": "최근 5년 같은 달 평균",
    "supply": "생산량으로 계산한 값만",
    "linked_now": "깐마늘 예측 × 현재 통마늘/깐마늘 비율",
    "linked_12m": "깐마늘 예측 × 최근 12개월 비율",
    "linked_5y": "깐마늘 예측 × 최근 60개월 비율",
}
CUTS = {"12월 초": 11, "8월 초": 7}
PICK_YEARS = range(2017, 2022)
CHECK_YEARS = range(2022, 2027)


def reported_prices(path: Path) -> tuple[pd.Series, pd.Series]:
    """농업전망·관측월보에서 이은 월별 가격. 두 번째 값은 채점에 쓰는 달만 남긴 것이다."""
    df = pd.read_csv(path)
    df = df[df.kind == "month"]
    prices = pd.Series(df.krw_per_kg.to_numpy(float), pd.PeriodIndex(df.month, freq="M"))
    # 연산 평균에 맞춰 채웠거나 그래프에서 읽은 달은 배우는 데만 쓴다.
    return prices, prices[df.method.isin(["reported", "derived"]).to_numpy()]


def api_prices(raw: pd.DataFrame) -> pd.Series:
    """aT 연월별 가격의 난지형 피마늘 중도매가(상품), 원/kg."""
    df = raw.assign(month=pd.PeriodIndex(raw.exmn_ym, freq="M"),
                    kg=_num(raw.pmm_avgprc) / _num(raw.unit_sz))
    keep = ((df.se_nm == "중도매") & (df.grd_nm == "상품") & (df.unit == "kg") & (df.kg > 0)
            & df.vrty_nm.str.contains("난지|대서|남도"))
    if not keep.any():
        raise ValueError(f"난지형 피마늘 중도매가가 없습니다: {sorted(df.vrty_nm.unique())}")
    return _city_mean(df[keep])


def predictions(panel: pd.DataFrame, scored: pd.Series, year: int, cut_month: int) -> pd.DataFrame:
    """한 해를 한 시점에 예측한 모든 방법의 로그 가격."""
    cut = ym(year - 1 if cut_month == 11 else year, cut_month)
    bulb, peeled = CropModel(panel, "garlic", "bulb"), CropModel(panel, "garlic", "wholesale")
    df = bulb.predict(year, cut)
    base = peeled.predict(year, cut).set_index("month").log_price.reindex(df.month).to_numpy()
    ratio = (bulb.prices - peeled.prices).dropna()
    ratio = ratio[ratio.index <= cut]
    out = pd.DataFrame({
        "target_year": year, "month": df.month, "season": df.season,
        "design": df.log_price, "carry": df.log_current, "mean5": df.log_normal,
        "supply": df.supply_only, "linked_now": base + ratio.iloc[-1],
        "linked_12m": base + ratio.iloc[-12:].mean(), "linked_5y": base + ratio.iloc[-60:].mean(),
    })
    out[list(METHODS)] = np.exp(out[list(METHODS)])
    out["actual"] = out.month.map(scored)
    return out[out.month.dt.year >= year].dropna(subset=["actual"])


def backtest(panel: pd.DataFrame, scored: pd.Series, years: range) -> pd.DataFrame:
    frames = []
    for name, cut_month in CUTS.items():
        for year in years:
            frames.append(predictions(panel, scored, year, cut_month).assign(cut=name))
    return pd.concat(frames, ignore_index=True)


def errors(tested: pd.DataFrame) -> pd.DataFrame:
    methods = list(METHODS)
    out = tested[["cut", "target_year", "month", "season"]].copy()
    out[methods] = tested[methods].sub(tested.actual, axis=0).abs().div(tested.actual, axis=0) * 100
    return out


def forecast(panel: pd.DataFrame, tested: pd.DataFrame, year: int) -> pd.DataFrame:
    """전년 12월 초에 하는 예측. 폭은 과거 같은 시점 예측 오차의 80%가 들어오는 값이다."""
    df = CropModel(panel, "garlic", "bulb").predict(year, ym(year - 1, 11))
    past = tested[tested.cut == "12월 초"]
    spread = np.log(past.design / past.actual).abs().groupby(past.season).quantile(0.8)
    width = df.season.map(spread)
    out = df[["month", "season"]].copy()
    for column, shift in (("mid", 0), ("low", -width), ("high", width)):
        out[column] = (np.exp(df.log_price + shift) / 10).round().astype(int) * 10
    return out


def intake_forecast(panel: pd.DataFrame, intake: pd.Series, year: int) -> float:
    """저장·가공업체 입고가격. 6~12월 도매가 예측에 최근 5년 입고가/도매가 비율을 곱한다."""
    bulb = CropModel(panel, "garlic", "bulb")
    df = bulb.predict(year, ym(year - 1, 11))
    log_bulb = df[df.season == "main"].log_price.mean()
    ratios = []
    for y in range(year - 5, year):
        known = bulb.prices.reindex(pd.period_range(ym(y, 6), min(ym(y, 12), ym(year - 1, 11)), freq="M"))
        ratios.append(np.log(intake[y]) - known.mean())
    return float(np.exp(log_bulb + np.mean(ratios)))


def storage(prices: pd.Series, loss: float = 0.13) -> pd.DataFrame:
    """7월에 파는 대신 이듬해 2월까지 보관했을 때 손에 남는 차이(%). 창고비는 빼지 않았다."""
    rows = []
    for year in range(prices.index.min().year, prices.index.max().year):
        july, february = prices.get(ym(year, 7), np.nan), prices.get(ym(year + 1, 2), np.nan)
        rows.append({"crop_year": year, "july": july, "february": february,
                     "gain_pct": round((february * (1 - loss) / july - 1) * 100, 1)})
    return pd.DataFrame(rows).dropna()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--year", type=int, default=2027, help="예측할 해")
    p.add_argument("--out", type=Path, default=Path("data/processed/garlic_bulb"))
    a = p.parse_args()

    panel = build_panel(a.data_dir, weather=False)
    months = pd.PeriodIndex(panel[panel["item"] == "garlic"].month)
    try:
        prices = scored = api_prices(load_raw(a.data_dir, "monthly_price", "garlic_bulb"))
        print("자료: aT 연월별 가격")
    except FileNotFoundError:
        prices, scored = reported_prices(a.data_dir / "events" / "garlic_bulb_price.csv")
        print("자료: 농업전망·관측월보에서 이은 가격")
    panel.loc[panel["item"] == "garlic", "bulb"] = prices.reindex(months).to_numpy()

    tested = backtest(panel, scored, range(PICK_YEARS.start, CHECK_YEARS.stop))
    err = errors(tested)
    err["period"] = np.where(err.target_year.isin(PICK_YEARS), "고르기", "확인")
    methods = list(METHODS)
    total = err.groupby(["cut", "season"])[methods].mean().round(1)
    by_period = err.groupby(["cut", "period"])[methods].mean().round(1)
    by_season_period = err.groupby(["cut", "season", "period"])[methods].mean().round(1)
    by_year = err.groupby(["cut", "target_year"])[methods].mean().round(1)
    a.out.mkdir(parents=True, exist_ok=True)
    tested.to_csv(a.out / "backtest.csv", index=False)
    for name, table in (("by_season", total), ("by_period", by_period),
                        ("by_season_period", by_season_period), ("by_year", by_year)):
        table.to_csv(a.out / f"{name}.csv")
        print(f"\n[{name}]\n{table.to_string()}")

    ahead = forecast(panel, tested, a.year)
    ahead.to_csv(a.out / f"forecast_{a.year}.csv", index=False)
    print(f"\n[{a.year}년 예측, 원/kg]\n{ahead.to_string(index=False)}")
    events = pd.read_csv(a.data_dir / "events" / "garlic_bulb_price.csv")
    intake = events[events.kind == "intake"].set_index("crop_year").krw_per_kg.astype(float)
    rows = pd.DataFrame([{"crop_year": y, "forecast": intake_forecast(panel, intake, y),
                          "actual": intake.get(y, np.nan)} for y in range(PICK_YEARS.start, a.year + 1)]).round(0)
    rows["error_pct"] = ((rows.forecast / rows.actual - 1).abs() * 100).round(1)
    rows.to_csv(a.out / "intake.csv", index=False)
    print(f"\n[입고가격, 평균 오차 {rows.error_pct.mean():.1f}%]\n{rows.to_string(index=False)}")
    kept = storage(scored)
    kept.to_csv(a.out / "storage.csv", index=False)
    print(f"\n[7월 판매 대신 2월까지 보관, 이득 {(kept.gain_pct > 0).sum()}/{len(kept)}해]\n{kept.to_string(index=False)}")


if __name__ == "__main__":
    main()
