"""예측 시점 뒤의 자료를 바꾸거나 없애도 예측이 그대로인지 확인한다.

    python scripts/research/leak_check.py --data-dir data --out data/processed/research

1. scramble: 예측 시점 뒤의 가격과 그때 발표되지 않은 생산량을 엉뚱한 값으로 바꾼다. 예측이 달라지면 유출이다.
2. raw: 원본에서 예측 시점 뒤의 달을 지우고 월 가격부터 다시 만든다. 조사 도시를 고르는 데 전체 기간을 쓰는지 드러난다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common
import crops
import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import panel as pn
from farmprice.model.forecast import ym

YEARS = (2016, 2021, 2026)  # 모든 달의 예측을 보되 시간을 줄이려고 해를 셋만 고른다


def scramble(crop: crops.Crop, cut: pd.Period) -> None:
    """crop의 자료 가운데 cut에 알 수 없던 것을 바꾼다."""
    prices = crop.prices.copy()
    prices[prices.index > cut] += 5
    crop.prices = crop.model.prices = prices
    crop._normal, crop._slope = {}, {}
    if crop.is_fruit:
        s = crop.model.supply.copy()
        year = (cut + 1).year  # 통계는 그해 12월 하순에 나와 이듬해 1월 초부터 안다
        s.loc[s.index >= year, "production_kt"] *= 9
        s.loc[s.index > year + (cut.month >= 11), "planned_area_ha"] *= 9
        for m in range(7, 13):
            s.loc[[y for y in s.index if ym(y, m) > cut + 1], f"est_{m}_kt"] *= 9
        crop.model.supply = s
    else:
        s = crop.model.supply
        last = cut.year if cut.month >= fc.PRODUCTION_KNOWN else cut.year - 1
        far = lambda v, y: v.where(v.index <= y, v * 9)  # noqa: E731
        crop.model.supply = fc.Supply(far(s.production, last), far(s.crop_yield, last),
                                      far(s.planned_area, (cut + 2).year))


def check_scramble(data_dir: Path, item: str) -> dict:
    clean, dirty = crops.Crop(data_dir, item), crops.Crop(data_dir, item)
    worst, worst_grid, n, supply = 0.0, 0.0, 0, clean.model.supply
    for year in YEARS:
        for cut in pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M"):
            dirty.prices, dirty.model.supply = clean.prices, supply
            scramble(dirty, cut)
            a, b = clean.production(year, cut), dirty.production(year, cut)
            worst = max(worst, (a.value - b.value).abs().max())
            (_, x, u), (_, y, v) = clean.grid(year, cut), dirty.grid(year, cut)
            worst_grid = max(worst_grid, np.nanmax(np.abs(x - y)), np.nanmax(np.abs(u - v)))
            n += len(a)
    return {"item": item, "predictions": n, "worst_production": worst, "worst_candidates": worst_grid}


def check_raw(data_dir: Path, item: str) -> dict:
    """12월 초 예측만 원본을 잘라 다시 만든다."""
    full, load, rows = crops.Crop(data_dir, item), pn.load_raw, []
    try:
        for year in range(common.SELECT[0], common.CONFIRM[1] + 1):
            cut = ym(year - 1, 11)

            def cut_load(d, source, name, _cut=cut):
                raw = load(d, source, name)
                return raw[raw.exmn_ym.astype(str) <= _cut.strftime("%Y%m")] if source == "monthly_price" else raw

            pn.load_raw = fr.load_raw = cut_load
            part = crops.Crop(data_dir, item)
            a, b = full.production(year, cut), part.production(year, cut)
            real = a.month.map(full.actual).astype(float)
            rows.append(pd.DataFrame({"full": common.ape(a.value, real), "part": common.ape(b.value, real),
                                      "gap": (a.value - b.value).abs() * 100}).dropna())
    finally:
        pn.load_raw = fr.load_raw = load
    d = pd.concat(rows)
    return {"item": item, "mape_full": d.full.mean(), "mape_truncated": d.part.mean(), "worst_gap_pct": d.gap.max()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        a = pd.DataFrame(list(pool.map(check_scramble, [args.data_dir] * len(crops.ITEMS), crops.ITEMS)))
    b = pd.DataFrame([check_raw(args.data_dir, i) for i in crops.ITEMS])
    a.merge(b, on="item").to_csv(args.out / "leak_check.csv", index=False, float_format="%.6f")
    print(a.to_string(index=False), "\n", b.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
