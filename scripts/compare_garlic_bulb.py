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
    """농업전망·관측월보에서 옮긴 월별 가격과 연산(6월~이듬해 5월) 평균."""
    df = pd.read_csv(path)
    month = df[df.kind == "month"]
    monthly = pd.Series(month.krw_per_kg.to_numpy(float), pd.PeriodIndex(month.month, freq="M"))
    yearly = df[df.kind == "crop_year"].set_index("crop_year").krw_per_kg.astype(float)
    return monthly, yearly


def fill_with_crop_year(monthly: pd.Series, yearly: pd.Series, months: pd.PeriodIndex) -> pd.Series:
    """월별 가격이 시작되기 전은 그 연산 평균으로 채운다. 채운 달은 배우는 데만 쓰고 채점하지 않는다."""
    crop_year = months.year - (months.month < 6)
    filled = pd.Series(yearly.reindex(crop_year).to_numpy(), months)
    return monthly.reindex(months).where(months >= monthly.index.min(), filled)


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
    known = panel[panel["item"] == "garlic"].dropna(subset=["bulb"]).month
    frames = []
    for name, cut_month in CUTS.items():
        for year in years:
            cut = ym(year - 1 if cut_month == 11 else year, cut_month)
            # 채점용 월별 가격이 있는 시점부터만 예측한다. 연산 평균에는 그 뒤 달이 섞여 있다.
            if cut >= scored.index.min() and (known == cut).any():
                frames.append(predictions(panel, scored, year, cut_month).assign(cut=name))
    return pd.concat(frames, ignore_index=True)


def errors(tested: pd.DataFrame) -> pd.DataFrame:
    methods = list(METHODS)
    out = tested[["cut", "target_year", "month", "season"]].copy()
    out[methods] = tested[methods].sub(tested.actual, axis=0).abs().div(tested.actual, axis=0) * 100
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("data/processed/garlic_bulb"))
    a = p.parse_args()

    panel = build_panel(a.data_dir, weather=False)
    months = pd.PeriodIndex(panel[panel["item"] == "garlic"].month)
    try:
        scored = api_prices(load_raw(a.data_dir, "monthly_price", "garlic_bulb"))
        bulb = scored.reindex(months)
        print("자료: aT 연월별 가격")
    except FileNotFoundError:
        scored, yearly = reported_prices(a.data_dir / "events" / "garlic_bulb_price.csv")
        bulb = fill_with_crop_year(scored, yearly, months)
        print("자료: 농업전망·관측월보에서 옮긴 가격 (임시)")
    panel.loc[panel["item"] == "garlic", "bulb"] = bulb.to_numpy()

    tested = backtest(panel, scored, range(PICK_YEARS.start, CHECK_YEARS.stop))
    err = errors(tested)
    err["period"] = np.where(err.target_year.isin(PICK_YEARS), "고르기", "확인")
    methods = list(METHODS)
    total = err.groupby(["cut", "season"])[methods].mean().round(1)
    by_period = err.groupby(["cut", "period"])[methods].mean().round(1)
    by_year = err.groupby(["cut", "target_year"])[methods].mean().round(1)
    a.out.mkdir(parents=True, exist_ok=True)
    tested.to_csv(a.out / "backtest.csv", index=False)
    for name, table in (("by_season", total), ("by_period", by_period), ("by_year", by_year)):
        table.to_csv(a.out / f"{name}.csv")
        print(f"\n[{name}]\n{table.to_string()}")


if __name__ == "__main__":
    main()
