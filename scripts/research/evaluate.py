"""기준 모델의 모든 지표와 조건별 오차를 낸다.

    python scripts/research/evaluate.py --out data/processed/research

crops.py와 livestock.py의 예측 csv가 필요하다. A는 전년 12월 초 예측만, B는 매달 예측 모두다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
import pandas as pd


def load(out: Path) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(out / f"{n}_predictions.csv") for n in ("crops", "livestock")], ignore_index=True)
    d = d[d.year.between(common.SELECT[0], common.CONFIRM[1])].dropna(subset=["actual"])
    e = (np.exp(d.base - d.actual) - 1) * 100
    move = d.actual - d.now
    return d.assign(
        ape=e.abs(), bias=e, target_month=d.month.str[5:7], quarter=(d.month.str[5:7].astype(int) + 2) // 3,
        cut_month=d.cut.str[5:7], period=np.where(d.stored.eq(True), "저장분", np.where(d.stored.isna(), "전체", "햇작물")),
        move=np.select([move > np.log(1.3), move > common.FLAT, move < -np.log(1.3), move < -common.FLAT],
                       ["급등(30%+)", "상승", "급락(30%+)", "하락"], "보합"),
        supply_state=np.select([d.supply < -0.05, d.supply > 0.05, d.supply.notna()], ["부족", "과잉", "보통"], "해당 없음"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = load(args.out)
    views = {"A": d[d.cut_month == "11"], "B": d}
    table = pd.DataFrame([{"view": v, "item": i, **common.metrics(g, "base")}
                          for v, x in views.items() for i, g in x.groupby("item", sort=False)])
    table.to_csv(args.out / "metrics.csv", index=False, float_format="%.3f")
    print(table.round(2).to_string(index=False))
    parts = []
    for view, x in views.items():
        for by in ("year", "target_month", "quarter", "h", "period", "move", "supply_state", "cut_month"):
            g = x.groupby(["item", by])
            t = g.agg(n=("ape", "size"), mape=("ape", "mean"), bias=("bias", "mean"), p90=("ape", lambda s: s.quantile(0.9)))
            parts.append(t.rename_axis(["item", "value"]).reset_index().assign(view=view, by=by))
    errors = pd.concat(parts)[["view", "item", "by", "value", "n", "mape", "bias", "p90"]]
    errors.to_csv(args.out / "error_breakdown.csv", index=False, float_format="%.2f")
    for view, by in (("A", "move"), ("A", "supply_state"), ("B", "h")):
        print(f"\n{view} {by}\n", errors[(errors["view"] == view) & (errors.by == by)].pivot(
            index="item", columns="value", values="mape").round(1).to_string())


if __name__ == "__main__":
    main()
