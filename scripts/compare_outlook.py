"""농업관측센터 돼지 월보의 도매가 전망과 우리 도매가 예측을 같은 달로 견준다. 규칙은 docs/pork-data-plan.md.

    python scripts/compare_outlook.py --data-dir data --out data/processed/comparison_outlook --ai-model amazon/chronos-2

raw/krei_pork_outlook/pork_outlook.csv(issue, month, low, high)가 필요하다. 월보는 그달 초나 전달 말에 나와
전달 평균가까지 아는 것으로 보고, 우리도 전달까지의 가격으로 예측한 값을 쓴다. 전망은 범위의 가운데 값이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from compare_farms import tested

from farmprice.model import livestock as ls

CONFIRM = (2022, 2026)
LEADS = (1, 2, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ai-model", default=ls.AI_MODEL)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    k = pd.read_csv(args.data_dir / "raw" / "krei_pork_outlook" / "pork_outlook.csv")
    k["cut"] = pd.PeriodIndex(k.issue, freq="M") - 1
    k["month"] = pd.PeriodIndex(k.month, freq="M")
    k["krei"] = np.log((k.low + k.high) / 2)
    ours = tested(ls.build_panel(args.data_dir), "pork", "wholesale", ls.load_ai(args.ai_model))
    d = k.merge(ours[["cut", "month", "h", "year", "design", "actual"]], on=["cut", "month"]).dropna()
    d["blend"] = (d.krei + d.design) / 2
    for name in ("design", "krei", "blend"):
        d[f"{name}_err"] = np.abs(np.exp(d[name] - d.actual) - 1) * 100
    d["inside"] = np.exp(d.actual).between(d.low, d.high)
    errors = ["design_err", "krei_err", "blend_err"]
    d.sort_values(["month", "h"]).to_csv(args.out / "outlook_pairs.csv", index=False, float_format="%.4f")
    print(d[d.h <= 3].assign(actual=np.exp(d.actual).round(), ours=np.exp(d.design).round())[
        ["issue", "month", "h", "low", "high", "ours", "actual", *errors]].round(1).to_string(index=False))
    for first, last in ((2018, 2021), CONFIRM):
        for leads in ((1,), LEADS):
            p = d[d.year.between(first, last) & d.h.isin(leads)]
            yearly = p.groupby("year")[errors].mean()
            print(f"\n{first}~{last}년, {min(leads)}~{max(leads)}달 앞, {len(p)}번, 전망 범위에 든 비율 {p.inside.mean():.0%}")
            print(p[errors].mean().round(2).to_string())
            print("반씩 섞은 값이 나은 해", int((yearly.blend_err < yearly.design_err).sum()), "/", len(yearly))
            print(yearly.round(1).to_string())


if __name__ == "__main__":
    main()
