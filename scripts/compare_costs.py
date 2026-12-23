"""KOSIS 농가구입가격지수가 네 품목 예측에 도움이 되는지 시험한다. 규칙은 docs/method-comparison.md의 "농가 비용 지수".

    python scripts/compare_costs.py --data-dir data --out data/processed/comparison_costs --ai-model amazon/chronos-2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_factors as cf
import compare_methods as cm
import pandas as pd
from compare_farms import tested

from farmprice.model import livestock as ls

PREFIX = "농가구입가격지수"
GROUPS = [("onion", ["wholesale", "retail"]), ("garlic", ["wholesale", "retail"]),
          *((item, [market]) for item in ls.ITEMS for market in ls.MARKETS)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    parser.add_argument("--draws", type=int, default=cf.DRAWS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, panel, ai, out = cm.Data(args.data_dir), ls.build_panel(args.data_dir), ls.load_ai(args.ai_model), []
    for item, markets in GROUPS:
        singles, tables = [], []
        for market in markets:
            df = tested(panel, item, market, ai) if item in ls.ITEMS else cm.pairs(data, item, market)
            singles.append(cf.Single(df))
            table, _, _ = cf.from_files(data, item, pd.PeriodIndex(singles[-1].cuts, freq="M"))
            tables.append(table[[c for c in table if c.startswith(PREFIX)]])
        one, line = cf.test_singles(item, singles, tables, {}, dict.fromkeys(tables[0], "생산 비용"), args.draws)
        out.append(one.assign(market="+".join(markets), fake_line=line))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(args.out / "costs.csv", index=False, float_format="%.3f")
    print(out.drop(columns="category").round(2).to_string())


if __name__ == "__main__":
    main()
