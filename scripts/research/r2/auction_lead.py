"""3회차: 가락시장 경락가가 중도매가를 앞서는지 2018~2026년으로 정식 채점한다. 계획은 00_RESEARCH_PLAN.md의 덧붙임 2.

    python scripts/research/r2/auction_lead.py --data-dir data --out data/processed/research-r2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import daily as D
import numpy as np
import pandas as pd
import short_term as S
from judge import judge

TARGETS = ("d1", "d3", "d7", "d14", "d21", "d30", "avg7", "avg30")
START, FIRST = pd.Timestamp(2018, 7, 1), 2020
BOX = {"onion": (10, 20), "pear": (7.5, 15)}
MIN_TRADES = 5
MORE = ["auction_gap", "won_1d", "won_week", "won_month", "grade_spread", "origin_hhi"]


def pick(trades: pd.DataFrame, item: str) -> pd.DataFrame:
    """국산 상자 단위 거래. 배의 품종 이름은 2024년 9월부터 없어 그 뒤 8~9월을 뺀다(원황이 섞인다)."""
    n = trades.name
    if item == "onion":
        ok = n.str.match(r"^(?:\[양파\]|양파$)") & ~n.str.contains("수입|깐|자주|적양파")
    else:
        ok = n.str.match(r"^\[배\].*신고") | n.eq("배") | n.eq("[배]배")
        ok &= ~trades.date.dt.month.isin((8, 9))
    domestic = ~trades.origin.fillna("").str.contains("수입|중국|일본|미국|뉴질랜드|네덜란드|칠레|베트남")
    d = trades[ok & domestic & trades.kg.between(*BOX[item]) & (trades.price > 0)].copy()
    d["won"] = d.price / d.kg
    middle = d.groupby("date").won.transform("median")
    return d[d.won.between(middle / 5, middle * 5)]


def by_day(d: pd.DataFrame) -> pd.DataFrame:
    top, low = d[d.grade == "특(1등)"].groupby("date").won, d[d.grade == "보통(3등)"].groupby("date").won
    out = pd.DataFrame({"won": top.median().where(top.size() >= MIN_TRADES), "trades": top.size()})
    out["low_won"] = low.median().where(low.size() >= MIN_TRADES)
    region = d.assign(r=d.origin.fillna("").str.split().str[0].str[:2]).groupby(["date", "r"]).size()
    out["origin_hhi"] = (region / region.groupby("date").transform("sum")).pow(2).groupby("date").sum()
    return out


def signals(day: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    day = day.dropna(subset=["won"])
    w = np.log(day.won)
    s = pd.DataFrame({"won_1d": w.diff(), "won_week": w - w.rolling("7D").mean(), "won_month": w - w.rolling("28D").mean(),
                      "grade_spread": (w - np.log(day.low_won)).rolling("14D", min_periods=3).mean(),
                      "origin_hhi": day.origin_hhi.rolling("7D").mean() - day.origin_hhi.rolling("56D").mean()})
    out = s.reindex(price.index, method="ffill", limit=3)
    gap = w.reindex(price.index, method="ffill", limit=3) - price
    out["auction_gap"] = gap - gap.rolling("60D", min_periods=20).mean()
    return out


def run(preds: pd.DataFrame, x: pd.DataFrame, item: str, target: str, best: str) -> pd.DataFrame:
    f = preds[(preds["item"] == item) & (preds.target == target)].set_index("date").join(x)
    f = f[(f.index >= START) & f.auction_gap.notna()]
    f["model"], out = f[best], []
    end = D.target_end(f.index, target)
    for year in range(FIRST, S.LAST + 1):
        learn = f[(end < pd.Timestamp(year, 1, 1)) & f.actual.notna()]
        test = f[f.index.year == year].copy()
        for name, base, cols in (("gap", "last", ["auction_gap"]), ("gap_more", "last", MORE), ("best_gap", "model", ["auction_gap"])):
            fit = S.ridge_fit(learn[cols].to_numpy(), (learn.actual - learn[base]).to_numpy())
            test[name] = test[base] + fit(test[cols].to_numpy())
        out.append(test)
    return pd.concat(out).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trades = pd.read_parquet(args.out / "garak_trades.parquet")
    preds, judged = pd.read_parquet(args.out / "short_term.parquet"), pd.read_csv(args.out / "judge_A.csv")
    names = ["gap", "gap_more", "best_gap"]
    days, parts, tables = [], [], []
    for item in BOX:
        day = by_day(pick(trades, item))
        days.append(day.assign(item=item))
        x = signals(day, D.load(args.data_dir, item).price)
        for target in TARGETS:
            j = judged[(judged["item"] == item) & (judged.target == target)]
            best = j.loc[j["select"].idxmin(), "candidate"]
            p = run(preds, x, item, target, best)
            t = judge(p, target, names)
            same = judge(p, target, names, base="model").set_index("candidate")
            fresh = judge(p[~p.date.dt.year.eq(2022)], target, names).set_index("candidate")
            t["model"], t["model_mape"] = best, t.candidate.map(same.confirm_base)
            t["vs_model"], t["years_vs_model"] = t.candidate.map(same.relative_gain), t.candidate.map(same.better_years)
            t["gain_2023_2026"] = t.candidate.map(fresh.relative_gain)
            t.loc[(t.decision != "REJECT") & (t.vs_model <= 0), "decision"] = "REJECT"
            tables.append(t.assign(item=item))
            parts.append(p[["item", "target", "date", "now", "actual", "last", "model", *names]])
    pd.concat(days).to_csv(args.out / "garak_daily.csv")
    pd.concat(parts).to_parquet(args.out / "auction_lead.parquet", index=False)
    d = pd.concat(tables)
    d.to_csv(args.out / "loop3_auction.csv", index=False)
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()
