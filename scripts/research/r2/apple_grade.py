"""묶음 W4: 가락시장 후지의 등급 차이와 특 비중이 사과 도매가를 먼저 말하는지 2018-07~2024-08로 채점한다.

    python scripts/research/r2/apple_grade.py --data-dir data --out data/processed/research-r2

계획은 00_RESEARCH_PLAN.md의 덧붙임 3. 2024년 9월부터 품종이 구분되지 않아 확인 기간이 세 해뿐이고, 최고 HOLD다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import daily as D
import numpy as np
import pandas as pd
import short_term as S
from auction_lead import MIN_TRADES, START
from judge import judge

TARGETS = ("d7", "d14", "d30", "avg30")
FIRST, LAST_DAY = 2020, pd.Timestamp(2024, 8, 31)
GRADE = ["grade_spread", "top_share"]
NAMES = {"gap": ("last", ["auction_gap"]), "grade": ("last", GRADE), "best_gap": ("model", ["auction_gap"]), "best_grade": ("model", GRADE)}


def pick(trades: pd.DataFrame) -> pd.DataFrame:
    n = trades.name
    ok = n.str.contains("[사과]", regex=False) & n.str.contains("후지|부사|미시마") & ~n.str.contains("로얄")
    d = trades[ok & (trades.kg == 10) & (trades.price > 0) & (trades.date <= LAST_DAY)].copy()
    d["won"] = d.price / d.kg
    middle = d.groupby("date").won.transform("median")
    return d[d.won.between(middle / 5, middle * 5)]


def by_day(d: pd.DataFrame) -> pd.DataFrame:
    top, next_ = d[d.grade == "특(1등)"].groupby("date").won, d[d.grade == "상(2등)"].groupby("date").won
    out = pd.DataFrame({"won": top.median().where(top.size() >= MIN_TRADES), "top": top.size(), "trades": d.groupby("date").size()})
    out["next_won"] = next_.median().where(next_.size() >= MIN_TRADES)
    return out


def signals(day: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    w = np.log(day.won)
    share = lambda n: day.top.rolling(n).sum() / day.trades.rolling(n).sum()  # noqa: E731
    s = pd.DataFrame({"grade_spread": (w - np.log(day.next_won)).rolling("14D", min_periods=3).mean(),
                      "top_share": share("28D") - share("84D")})
    out = s.reindex(price.index, method="ffill", limit=3)
    gap = w.dropna().reindex(price.index, method="ffill", limit=3) - price
    return out.assign(auction_gap=gap - gap.rolling("60D", min_periods=20).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    day = by_day(pick(pd.read_parquet(args.out / "garak_trades.parquet")))
    x = signals(day, D.load(args.data_dir, "apple").price)
    preds, judged, tables = pd.read_parquet(args.out / "short_term.parquet"), pd.read_csv(args.out / "judge_A.csv"), []
    for target in TARGETS:
        j = judged[(judged["item"] == "apple") & (judged.target == target)]
        f = preds[(preds["item"] == "apple") & (preds.target == target)].set_index("date").join(x)
        f = f[(f.index >= START) & (f.index <= LAST_DAY)].dropna(subset=["auction_gap", *GRADE])
        f["model"], end, out = f[j.loc[j["select"].idxmin(), "candidate"]], D.target_end(f.index, target), []
        for year in range(FIRST, LAST_DAY.year + 1):
            learn, test = f[(end < pd.Timestamp(year, 1, 1)) & f.actual.notna()], f[f.index.year == year].copy()
            for name, (base, cols) in NAMES.items():
                test[name] = test[base] + S.ridge_fit(learn[cols].to_numpy(), (learn.actual - learn[base]).to_numpy())(test[cols].to_numpy())
            out.append(test)
        p = pd.concat(out).reset_index()
        t = judge(p, target, list(NAMES))
        same = judge(p, target, list(NAMES), base="model").set_index("candidate")
        t["model_mape"], t["vs_model"] = t.candidate.map(same.confirm_base), t.candidate.map(same.relative_gain)
        good = (t["select"] < t.select_base) & (t.relative_gain >= 0.05) & (t.better_years == 3) & (t.gain_high < 0) & (t.tail_change <= 0.05)
        t["decision"] = np.where(good & t.challenger & (t.vs_model > 0), "HOLD", "REJECT")
        tables.append(t.assign(item="apple"))
    d = pd.concat(tables)
    d.to_csv(args.out / "apple_grade.csv", index=False)
    season = day.groupby(day.index.to_period("M")).agg(top=("top", "sum"), trades=("trades", "sum"))
    season.assign(share=season.top / season.trades).to_csv(args.out / "apple_grade_months.csv")
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()
