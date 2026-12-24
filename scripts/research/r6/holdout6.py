"""한 번도 일별 신호로 채점하지 않은 구간(돼지 2022-08~2025-01, 한우 2023~2025)을 굳힌 코드로 한 번 채점한다.

    python scripts/research/r6/frame6.py inputs|build … --week <daily.csv>; adapt6.py --tag holdout; shock6.py … --week <daily.csv>; score6.py --tag holdout
    python scripts/research/r6/holdout6.py --out out/r6 [--again]

기준은 RESEARCH_PLAN_R6.md 덧붙임 1. 결과 파일이 이미 있으면 멈춘다. --again은 재현 확인용이고 판정을 바꾸지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from judge6 import J5, ape, holm, tail

GAP = {"pork": ("2022-08", "2025-01"), "beef": ("2023-01", "2025-12")}  # 기준 달
METHODS = ["adapt_smooth", "fixed_share", "shock2", "S_last", "mtd_05", "S_mtd", "S_ma3", "S_ma7", "reanchor", "smooth_day", "bma", "stacking", "switch", "mean_revert",
           "last", "ma3", "ma7", "ma30", "mtd"]


def score(d: pd.DataFrame, base: str = "oper") -> pd.DataFrame:
    rows, b = [], pd.Series(ape(d[base], d.actual), d.index)
    for m in METHODS:
        e = pd.Series(ape(d[m], d.actual), d.index)
        gain = e - b
        low, high = J5.block_ci(d.goal, gain.to_numpy())
        year = gain.groupby(d.goal.str[:4]).mean()
        rows.append({"method": m, "n": len(d), "goals": d.goal.nunique(), "oper": b.mean(), "mape": e.mean(), "gain_pp": -gain.mean(), "relative_gain": 1 - e.mean() / b.mean(),
                     "ci_low": low, "ci_high": high, "p": J5.dm_pvalue(d.goal, gain.to_numpy()), "better_goals": (gain.groupby(d.goal).mean() < 0).mean(),
                     "better_years": f"{(year < 0).sum()}/{len(year)}", "tail_change": tail(e.to_numpy()) / tail(b.to_numpy()) - 1})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    target = args.out / "holdout_scores.csv"
    if target.exists() and not args.again:
        raise SystemExit("이미 채점했습니다. 새 구간은 한 번만 채점합니다.")
    d = pd.read_parquet(args.out / "scored_holdout.parquet")
    out = []
    for item, (lo, hi) in GAP.items():
        q = d[(d["item"] == item) & d.month.between(lo, hi) & d.actual.notna() & (d.seen.fillna(0) > 0)]
        for k in (1, 2, 3):
            g = q[q.k == k].dropna(subset=["oper", *METHODS])
            sets = {"all": g} | ({"early": g[g.s < 1 / 3], "middle": g[g.s.between(1 / 3, 2 / 3)], "late": g[g.s > 2 / 3], "day23": g[g.on == 23], "day28": g[g.on == 28]} if k == 1 else {})
            out += [score(s).assign(item=item, k=k, sample=name) for name, s in sets.items()]
    t = pd.concat(out, ignore_index=True)
    first = t.method.isin(["adapt_smooth", "fixed_share", "shock2", "S_last"]) & (t.k == 1) & (t["sample"] == "all") & (t["item"] == "pork")
    t.loc[first, "holm_p"] = t[first].method.map(holm(t[first].set_index("method").p.to_dict()))
    t.to_csv(target, index=False)
    q = d[(d["item"] == "pork") & d.month.between(*GAP["pork"]) & d.actual.notna() & (d.seen.fillna(0) > 0) & (d.k == 1)]
    score(q, "S_last").rename(columns={"oper": "S_last"}).to_csv(args.out / "holdout_vs_s_last.csv", index=False)
    print(t[(t.k == 1) & t["sample"].isin(["all", "late"])].round(3).to_string())
    print(t[(t.k > 1) & t.method.isin(["adapt_smooth", "S_last", "shock2"])].round(3).to_string())


if __name__ == "__main__":
    main()
