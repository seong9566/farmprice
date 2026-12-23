"""돼지고기 재고와 도축 마릿수가 돼지 예측에 도움이 되는지 시험한다. 규칙은 docs/pork-data-plan.md.

    python scripts/compare_stocks.py --data-dir data --out data/processed/comparison_stocks --ai-model amazon/chronos-2

raw/kmta/pork_stock.csv(month, origin, part, ton)와 raw/kmta/slaughter.csv(month, pork)가 필요하다.
수입 재고는 자료가 짧아 2017~2021년을 볼 수 없다. 이런 요인은 확인 기간이 좋아도 통과시키지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_factors as cf
import numpy as np
import pandas as pd
from compare_farms import tested

from farmprice.model import livestock as ls

STOCK_RELEASED = 2
IMPORT_FROM = "2019-01"  # 이때 수입 재고가 절반으로 줄었다가 1년 동안 두 배로 늘었다. 조사 범위가 바뀐 것으로 보여 앞은 버린다.


def monthly(s: pd.Series) -> pd.Series:
    """빠진 달을 빈칸으로 두어 전년 같은 달과 바르게 견준다."""
    s = s[s > 0].sort_index()
    return np.log(s.reindex(pd.period_range(s.index[0], s.index[-1], freq="M")))


def stock_factors(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(folder / "pork_stock.csv")
    d["month"] = pd.PeriodIndex(d.month, freq="M")
    home, abroad = (d[d.origin == o].pivot(index="month", columns="part", values="ton") for o in ("국내산", "수입산"))
    abroad = abroad[IMPORT_FROM:]
    meat = abroad["합계"] - abroad["부산물"].fillna(0)
    total = monthly(home["합계"])
    stock = {"국내산 재고": total.diff(12),
             "국내산 재고(뒷다리 제외)": monthly(home["합계"] - home["뒷다리"]).diff(12),
             "국내산 삼겹살 재고": monthly(home["삼겹살"]).diff(12), "국내산 재고 3개월 변화": total.diff(3),
             "수입 재고": monthly(meat).diff(12), "수입 삼겹살 재고": monthly(abroad["삼겹살"]).diff(12),
             "국내산+수입 재고": monthly((home["합계"] + meat).dropna()).diff(12)}
    k = pd.read_csv(folder / "slaughter.csv")
    head = pd.Series(k.pork.to_numpy(float), pd.PeriodIndex(k.month, freq="M")).sort_index()
    slaughter = {"도축 마릿수(지난달)": monthly(head).diff(12), "도축 마릿수(석 달)": monthly(head.rolling(3).sum()).diff(12)}
    return pd.DataFrame(stock), pd.DataFrame(slaughter)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    parser.add_argument("--draws", type=int, default=cf.DRAWS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel, ai, out = ls.build_panel(args.data_dir), ls.load_ai(args.ai_model), []
    stock, slaughter = stock_factors(args.data_dir / "raw" / "kmta")
    for market in ls.MARKETS:
        single = cf.Single(tested(panel, "pork", market, ai))
        cuts = pd.PeriodIndex(single.cuts, freq="M")
        table = stock.reindex(cuts - STOCK_RELEASED).set_axis(cuts).join(slaughter)
        one, line = cf.test_singles("pork", [single], [table], {}, dict.fromkeys(table, "재고·도축"), args.draws)
        out.append(one.assign(market=market, fake_line=line))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(args.out / "stocks.csv", index=False, float_format="%.3f")
    print(out.drop(columns=["item", "category"]).round(2).to_string())


if __name__ == "__main__":
    main()
