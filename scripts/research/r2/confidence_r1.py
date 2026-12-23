"""1차의 "70% 넘게 확신한 예측의 적중률"(돼지 93%, 양파 88%)이 몇 개의 독립된 때에서 나왔는지 센다.

    python scripts/research/r2/confidence_r1.py --r1 data/processed/research-r1 --out data/processed/research-r2

1차 direction()과 같은 확률을 다시 만든 뒤, 같은 목표 달을 여러 번 맞힌 것을 하나로 묶고, 철만 아는 규칙(앞선 해들의 같은 달
움직임 가운데 가장 흔한 방향)이 같은 예측에서 얼마나 맞았는지 견준다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import common  # noqa: E402
from direction import wilson  # noqa: E402

FROM = common.SELECT[0]


def split(v) -> np.ndarray:
    return np.where(v > common.FLAT, 2, np.where(v < -common.FLAT, 0, 1))


def chances(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["actual", "base"]).assign(e=lambda d: d.actual - d.base)
    key = df.get("stored", pd.Series(False, df.index)).astype(int) * 2 + (df.h > 3).astype(int)
    truth, rows = pd.Series(split(df.actual - df.now), df.index), []
    to, cut = (pd.PeriodIndex(df[c], freq="M") for c in ("month", "cut"))
    df = df.assign(goal=to, at=cut, truth=truth)
    for c in cut[df.year >= FROM].unique():
        for k in key.unique():
            p, n = (to <= c) & (key == k), (cut == c) & (key == k) & (df.year >= FROM)
            e = df.e[p].to_numpy()
            for r in df[n].itertuples():
                prob = np.bincount(split(r.base - r.now + e), minlength=3) / len(e)
                past = df[p & (df.goal.dt.month == r.goal.month) & (df.h == r.h)]
                usual = np.bincount(past.truth, minlength=3).argmax() if len(past) >= 3 else -1
                rows.append({"cut": r.at, "goal": r.goal, "h": r.h, "year": r.year, "confidence": prob.max(), "said": prob.argmax(),
                             "truth": r.truth, "usual": usual})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for f in ("crops_predictions.csv", "livestock_predictions.csv"):
        for item, g in pd.read_csv(args.r1 / f).groupby("item"):
            d = chances(g)
            s = d[d.confidence >= 0.7].assign(right=lambda x: x.said == x.truth)
            if s.empty:
                rows.append({"item": item, "forecasts": len(d), "sure": 0})
                continue
            months = s.groupby("goal").right.mean()  # 목표 달 하나를 한 표로
            years = s.groupby("year").right.mean()
            low, high = wilson(months.mean(), len(months))
            rows.append({"item": item, "forecasts": len(d), "sure": len(s), "sure_pct": len(s) / len(d) * 100, "right": s.right.mean() * 100,
                         "all_right": (d.said == d.truth).mean() * 100, "goal_months": len(months), "right_by_month": months.mean() * 100,
                         "low95": low * 100, "high95": high * 100, "years": len(years), "worst_year": years.min() * 100,
                         "season_rule_right": (s.usual == s.truth).mean() * 100, "down_pct": (s.said == 0).mean() * 100,
                         "up_pct": (s.said == 2).mean() * 100, "near_pct": (s.h <= 3).mean() * 100,
                         "right_2022": s[s.year >= 2022].right.mean() * 100})
    r = pd.DataFrame(rows)
    r.to_csv(args.out / "confidence_r1.csv", index=False)
    print(r.round(1).to_string())


if __name__ == "__main__":
    main()
