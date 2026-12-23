"""사과·배 도매가 예측을 웹이 읽는 web/data/fruit/으로 옮긴다. 방법과 범위 폭은 docs/fruit.md.

    python scripts/export_fruit_web.py --data-dir data [--out web/data/fruit]

아직 자동 갱신에 들어 있지 않아, 새 달 가격을 받으면 직접 돌린다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from compare_fruit import AT_MAIN, AT_VARIETY, ITEMS, OLD_LAST, SELECT, Fruit, backtest, width

from farmprice.model.forecast import ym

METHOD = {"apple": "onion_rule", "pear": "season_supply"}  # docs/fruit.md에서 정한 도매가 방법
QUANTILE = 0.9  # 0.8로는 사과가 실제로 71%만 들어와 넓혔다
FIRST_MONTH = "2024-01"  # 저장소가 공개라 화면에 쓰는 달만 옮긴다


def export(data_dir: Path, item: str) -> dict[str, pd.DataFrame]:
    fruit = Fruit(data_dir, item, "wholesale")
    method, cut = METHOD[item], fruit.prices.index[-1]
    year = cut.year + 1
    tested = backtest({(item, "wholesale"): fruit})
    future = fruit.predict(year, cut)
    limit = width(tested, method, QUANTILE)
    shift = np.array([limit[k] for k in zip(future.stored, future.h > 3)])
    price = lambda log: (np.exp(log) / 10).round().astype(int) * 10  # noqa: E731
    past = fruit.prices[fruit.prices.index >= FIRST_MONTH]
    variety = lambda months: [AT_VARIETY[item].get(m.month, AT_MAIN[item]) for m in months]  # noqa: E731
    december = tested[(tested.cut.dt.month == 11) & (tested.year >= SELECT[0])]
    return {
        "history": pd.DataFrame({"month": past.index, "item": item, "variety": variety(past.index),
                                 "wholesale": np.exp(past).round().astype(int).to_numpy()}),
        "forecast": pd.DataFrame({"item": item, "month": future.month, "variety": variety(future.month),
                                  "stored": future.month <= ym(year, OLD_LAST), "mid": price(future[method]),
                                  "low": price(future[method] - shift), "high": price(future[method] + shift)}),
        "backtest": pd.DataFrame({"item": item, "target_year": december.year, "month": december.month, "h": december.h,
                                  "actual": np.exp(december.actual).round().astype(int),
                                  "model": np.exp(december[method]).round().astype(int)}),
        "supply": pd.DataFrame([{"item": item, "crop_year": y, "change_pct": round((np.exp(fruit.gap(y, cut)) - 1) * 100, 1)}
                                for y in (year - 1, year)]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("web/data/fruit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts = [export(args.data_dir, item) for item in ITEMS]
    for name in parts[0]:
        pd.concat([p[name] for p in parts]).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
