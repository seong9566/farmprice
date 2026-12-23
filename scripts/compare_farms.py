"""농장 폐업률이 한우·돼지 예측에 도움이 되는지 시험한다. 규칙은 docs/method-comparison.md의 "농장 폐업률".

    python scripts/compare_farms.py --data-dir data --out data/processed/comparison_farms --ai-model amazon/chronos-2

data/factors/supply.csv(연초 운영, 신규, 폐업·취소 농장수)가 필요하다. 시장마다 지금 쓰는 예측을 고쳐 본다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_factors as cf
import compare_methods as cm
import numpy as np
import pandas as pd

from farmprice.model import livestock as ls

SPEC = {"beef": "한우", "pork": "돼지"}


def farm_rates(path: Path, item: str, cuts: pd.PeriodIndex) -> pd.DataFrame:
    """예측하는 날(다음 달 5일)까지 알려진 가장 최근 해의 비율. 다 차지 않은 마지막 해는 known이 뒤라 빠진다."""
    d = pd.read_csv(path)
    d = d[(d["item"] == item) & d.factor.str.startswith(SPEC[item])]
    known = pd.to_datetime(d.groupby("month").known.max())
    wide = d.pivot(index="month", columns="factor", values="value")
    active, new, gone = (wide[f"{SPEC[item]} {name} 농장수"] for name in ("연초 운영", "신규 인허가", "폐업·취소"))
    rates = pd.DataFrame({"폐업률": gone / active, "신규 비율": new / active, "농장 수 변화율": (new - gone) / active})
    rates = rates[active >= 1000]  # 인허가 제도 초기에는 등록된 농장이 거의 없다
    rows = []
    for cut in cuts:
        day = (cut + 1).to_timestamp() + pd.Timedelta(days=cf.FORECAST_DAY - 1)
        seen = rates[known.reindex(rates.index) <= day]
        rows.append(seen.iloc[-1] if len(seen) else pd.Series(np.nan, rates.columns))
    return pd.DataFrame(rows, index=cuts)


def tested(panel: pd.DataFrame, item: str, market: str, ai: ls.PriceModel) -> pd.DataFrame:
    """2017년 전 오차로도 배워야 해서 ls.backtest와 달리 처음부터 모두 예측한다."""
    prices, frames = ls.log_prices(panel, item, market), []
    for cut in prices.index[ls.MIN_MONTHS - 1:-1]:
        df = ls.predict(prices, item, cut, min(cut + 12, prices.index[-1]))
        frames.append(df.assign(cut=cut, actual=df.month.map(prices)))
    df = pd.concat(frames, ignore_index=True)
    if (item, market) in ls.AI_BLEND:
        df = ls.blend_ai(df, prices, ai)
    return df.rename(columns={"log_price": "design"}).assign(year=df.month.dt.year)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    parser.add_argument("--draws", type=int, default=cf.DRAWS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel, ai, out = ls.build_panel(args.data_dir), ls.load_ai(args.ai_model), []
    for item in ls.ITEMS:
        for market in ls.MARKETS:
            single = cf.Single(tested(panel, item, market, ai))
            table = farm_rates(args.data_dir / "factors" / "supply.csv", item, pd.PeriodIndex(single.cuts))
            one, line = cf.test_singles(item, [single], [table], {}, dict.fromkeys(table, "사육·재고"), args.draws)
            out.append(one.assign(market=market, fake_line=line, base=cm.pct(single.d.design, single.d.actual)[
                single.d.year.between(cm.SELECT[0], cm.CONFIRM[1])].mean()))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(args.out / "farms.csv", index=False, float_format="%.3f")
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
