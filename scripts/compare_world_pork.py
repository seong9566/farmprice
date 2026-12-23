"""미국·유럽 돼지 가격이 국내 돼지 예측에 도움이 되는지 시험한다. 규칙은 docs/pork-data-plan.md.

    python scripts/compare_world_pork.py --data-dir data --out data/processed/comparison_world_pork --ai-model amazon/chronos-2

raw/world_pork_price(scripts/fetch_world_pork.py)가 필요하다. 원/달러 환율은 data/factors/import.csv에서 읽는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_factors as cf
import numpy as np
import pandas as pd
from compare_farms import tested
from compare_imports import FX

from farmprice.model import livestock as ls

US_RELEASED = 1  # IMF 월평균은 다음 달에 나온다. 유럽은 매주 나와 전달 평균까지 안다.
MONTHS = 3


def world_factors(data_dir: Path) -> pd.DataFrame:
    """색인은 예측할 때 마지막으로 아는 국내 가격의 달."""

    def monthly(path: Path, value: str) -> pd.Series:
        d = pd.read_csv(path)
        return pd.Series(np.log(d[value].astype(float)).to_numpy(), pd.PeriodIndex(d.month, freq="M")).sort_index()

    folder = data_dir / "raw" / "world_pork_price"
    us, eu = (monthly(folder / f"{name}_month.csv", "price") for name in ("us", "eu"))
    f = pd.read_csv(data_dir / "factors" / "import.csv")
    f = f[(f.factor == FX) & f["item"].isin(["all", "pork"])]
    won = pd.Series(np.log(f.value.astype(float)).to_numpy(), pd.PeriodIndex(f.month, freq="M")).sort_index()
    us, us_won = us.shift(US_RELEASED, freq="M"), (us + won).dropna().shift(US_RELEASED, freq="M")
    yearly = {name: s.rolling(MONTHS).mean().diff(12) for name, s in (("us", us), ("won", us_won), ("eu", eu))}
    return pd.DataFrame({
        "미국 가격, 전년 대비": yearly["us"],
        "미국 가격(원화), 전년 대비": yearly["won"],
        "미국 가격, 석 달 변화": us.diff(MONTHS),
        "유럽 가격, 전년 대비": yearly["eu"],
        "유럽 가격, 석 달 변화": eu.diff(MONTHS),
        "미국·유럽 평균, 전년 대비": (yearly["us"] + yearly["eu"]) / 2,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    parser.add_argument("--draws", type=int, default=cf.DRAWS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel, ai, out = ls.build_panel(args.data_dir), ls.load_ai(args.ai_model), []
    factors = world_factors(args.data_dir)
    for market in ls.MARKETS:
        single = cf.Single(tested(panel, "pork", market, ai))
        table = factors.reindex(pd.PeriodIndex(single.cuts, freq="M"))
        one, line = cf.test_singles("pork", [single], [table], {}, dict.fromkeys(table, "국제 가격"), args.draws)
        out.append(one.assign(market=market, fake_line=line))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(args.out / "world_pork.csv", index=False, float_format="%.3f")
    print(out.drop(columns=["item", "category"]).round(2).to_string())


if __name__ == "__main__":
    main()
