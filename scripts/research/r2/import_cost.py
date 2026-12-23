"""묶음 W2: 환율을 곱한 수입 원가, 국내산과 수입산의 가격 차이가 돼지·한우 월 예측을 고치는지 채점한다.

    python scripts/research/r2/import_cost.py --data-dir data --r1 data/processed/research-r1 --out data/processed/research-r2

계획은 00_RESEARCH_PLAN.md의 덧붙임 3. 원/유로는 raw/fred(EXUSEU.csv, EXKOUS.csv)에서 구한다.
운영 예측은 1차 livestock_predictions.csv의 base(돼지는 Chronos-2를 섞은 값)를 그대로 쓴다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))

import compare_factors as cf  # noqa: E402
import compare_methods as cm  # noqa: E402
from compare_stocks import stock_factors  # noqa: E402

from farmprice.model.panel import load_raw  # noqa: E402

MONTHS = 3
CUSTOMS_LATE, STOCK_LATE = 1, 2  # 통관 통계는 한 달, 재고는 두 달 늦게 안다
NORMAL = 36


def monthly(path: Path, column: str, date: str) -> pd.Series:
    d = pd.read_csv(path)
    s = pd.to_numeric(d[column], errors="coerce")
    return pd.Series(np.log(s).to_numpy(), pd.PeriodIndex(d[date], freq="M")).dropna().sort_index()


def import_cost(data_dir: Path, item: str, won: pd.Series) -> pd.Series:
    """석 달 합으로 낸 원화 수입 원가(원/kg, 로그). 색인은 통관한 달."""
    r = load_raw(data_dir, "customs_trade", item)
    month = pd.PeriodIndex(r.year.str.replace(".", "-", regex=False), freq="M")
    d = pd.DataFrame({"kg": cm.va.number(r.impWgt).to_numpy(), "usd": cm.va.number(r.impDlr).to_numpy()}, month).groupby(level=0).sum()
    d["krw"] = d.usd * np.exp(won.reindex(d.index))
    d = d.rolling(MONTHS).sum()
    return np.log(d.krw / d.kg)


def factors(data_dir: Path, item: str, price: pd.Series) -> pd.DataFrame:
    """색인은 예측할 때 마지막으로 아는 국내 가격의 달. price는 그달까지의 도매가(로그)."""
    fred = data_dir / "raw" / "fred"
    usd, won = (monthly(fred / f"{name}.csv", name, "observation_date") for name in ("EXUSEU", "EXKOUS"))
    late = lambda s, n: s.shift(n, freq="M")  # noqa: E731
    year = lambda s: s.rolling(MONTHS).mean().diff(12)  # noqa: E731
    cost = late(import_cost(data_dir, item, won), CUSTOMS_LATE)
    gap = (price - cost).dropna()
    fx = won.diff(MONTHS)
    out = {"원화 수입 원가, 석 달 변화": cost.diff(MONTHS),
           "국내가 ÷ 수입 원가, 3년 평균과의 차이": gap - gap.rolling(NORMAL, min_periods=24).mean(),
           "원/달러 석 달 오른 몫": fx.clip(lower=0), "원/달러 석 달 내린 몫": fx.clip(upper=0)}
    if item == "pork":
        world = data_dir / "raw" / "world_pork_price"
        eu, us = monthly(world / "eu_month.csv", "price", "month"), monthly(world / "us_month.csv", "price", "month")
        eu_won = (eu + usd + won).dropna()
        stock = late(stock_factors(data_dir / "raw" / "kmta")[0]["국내산 재고"], STOCK_LATE)
        out |= {"유럽 가격(원화), 전년 대비": year(eu_won), "유럽 가격(원화), 석 달 변화": eu_won.diff(MONTHS),
                "국제 가격 × 환율(전년 대비끼리 곱)": (year(eu) + year(late(us, 1))) / 2 * year(won),
                "국내산 재고 × 원화 수입 원가(전년 대비끼리 곱)": stock * cost.diff(12)}
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=cf.DRAWS)
    args = parser.parse_args()
    r1, out = pd.read_csv(args.r1 / "livestock_predictions.csv"), []
    for item in ("pork", "beef"):
        d = r1[r1["item"] == item].copy()
        d["cut"], d["month"] = (pd.PeriodIndex(d[c], freq="M") for c in ("cut", "month"))
        price = d.drop_duplicates("cut").set_index("cut").now.sort_index()
        single = cf.Single(d.assign(design=d.base))
        table = factors(args.data_dir, item, price).reindex(pd.PeriodIndex(single.cuts, freq="M"))
        one, line = cf.test_singles(item, [single], [table], {}, dict.fromkeys(table, "수입 원가"), args.draws)
        out.append(one.assign(fake_line=line, known=[int(table[f].notna().sum()) for f in one.factor]))
    out = pd.concat(out, ignore_index=True)
    out["decision"] = np.where(out["pass"], "PASS", "REJECT")
    out.to_csv(args.out / "import_cost.csv", index=False)
    print(out.drop(columns=["category"]).round(3).to_string())


if __name__ == "__main__":
    main()
