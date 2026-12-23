"""나라별 돼지고기 수입량과 수입단가가 돼지 예측에 도움이 되는지 시험한다. 규칙은 docs/pork-data-plan.md.

    python scripts/compare_imports.py --data-dir data --out data/processed/comparison_imports --ai-model amazon/chronos-2

raw/customs_trade/pork(관세청 월별 나라별 HS 0203)가 필요하다. 환율은 data/factors/import.csv에서 읽는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_factors as cf
import compare_methods as cm
import numpy as np
import pandas as pd
from compare_farms import tested

from farmprice.model import livestock as ls
from farmprice.model.panel import load_raw

EU = "AT BE BG CY CZ DE DK EE ES FI FR GR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split()
GROUPS = {"EU": "유럽연합", "US": "미국", "CA": "캐나다", "etc": "그 밖"}
MONTHS = 3  # 한 달 통관량은 들쭉날쭉해 석 달을 합친다
RELEASED = 1  # 그달 수입 통계는 다음 달 중순에 나온다. 다음 달 초 예측에는 전달까지만 쓴다.
FX = "원/달러 환율(월평균)"


def import_factors(data_dir: Path) -> pd.DataFrame:
    """전년 같은 때 대비 변화. 색인은 통관한 달."""
    r = load_raw(data_dir, "customs_trade", "pork")
    group = r.statCd.map(lambda c: "EU" if c in EU else c if c in GROUPS else "etc")
    month = pd.PeriodIndex(r.year.str.replace(".", "-", regex=False), freq="M")
    d = pd.DataFrame({"m": month, "g": group.to_numpy(), "kg": cm.va.number(r.impWgt).to_numpy(),
                      "usd": cm.va.number(r.impDlr).to_numpy()})
    d = d.groupby(["m", "g"])[["kg", "usd"]].sum().unstack(fill_value=0).rolling(MONTHS).sum()
    kg, usd = d["kg"], d["usd"]
    price, share = np.log(usd / kg), kg.div(kg.sum(axis=1), axis=0)
    out = {}
    for g, name in GROUPS.items():
        out[f"{name} 수입량"] = np.log(kg[g]).diff(12)
        if g != "etc":  # 그 밖은 나라 구성이 바뀌어 단가를 해마다 견줄 수 없다
            out[f"{name} 수입단가"] = price[g].diff(12)
    out["유럽연합 비중"], out["미국 비중"] = share["EU"].diff(12), share["US"].diff(12)
    # 나라 비중이 바뀐 효과를 뺀 단가: 전년 비중으로 나라별 단가 변화를 평균한다
    fixed = (price.diff(12) * share.shift(12)).sum(axis=1, min_count=len(GROUPS))
    f = pd.read_csv(data_dir / "factors" / "import.csv")
    f = f[(f.factor == FX) & f["item"].isin(["all", "pork"])]
    won = pd.Series(np.log(f.value.astype(float)).to_numpy(), pd.PeriodIndex(f.month, freq="M")).sort_index()
    out["비중 고정 수입단가(달러)"] = fixed
    out["비중 고정 수입단가(원)"] = fixed + won.rolling(MONTHS).mean().diff(12).reindex(fixed.index)
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    parser.add_argument("--draws", type=int, default=cf.DRAWS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel, ai, out = ls.build_panel(args.data_dir), ls.load_ai(args.ai_model), []
    factors = import_factors(args.data_dir)
    for market in ls.MARKETS:
        single = cf.Single(tested(panel, "pork", market, ai))
        cuts = pd.PeriodIndex(single.cuts, freq="M")
        table = factors.reindex(cuts - RELEASED).set_axis(cuts)
        one, line = cf.test_singles("pork", [single], [table], {}, dict.fromkeys(table, "나라별 수입"), args.draws)
        out.append(one.assign(market=market, fake_line=line))
    out = pd.concat(out, ignore_index=True)
    out.to_csv(args.out / "imports.csv", index=False, float_format="%.3f")
    print(out.drop(columns=["item", "category"]).round(2).to_string())


if __name__ == "__main__":
    main()
