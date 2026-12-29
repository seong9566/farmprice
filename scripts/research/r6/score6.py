"""날짜별 적응형(ADAPT)과 충격 분해(SHOCK)의 정식 채점.

    python scripts/research/r6/score6.py --out out/r6                # 판정표, 날짜·월·연도별 표
    python scripts/research/r6/score6.py --out out/r6 --tag holdout   # 새 구간(holdout6.py가 부른다)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from judge6 import CROPS, LIVESTOCK, ape, correct_many, judge

LIVE = ("pork", "beef")
KEYS = ["item", "month", "date", "k"]
SHOCK = ["shock2", "shock2_t", "local_level", "local_trend", "damped_trend", "mean_revert"]
ADAPT = ["adapt_smooth", "fixed_share", "smooth_day", "smooth_free", "fixed_share_arith", "fixed_share_day", "hedge", "ewa_fade", "bma", "stacking", "dynamic_pick",
         "gated_mix", "inverse_mse", "switch", "switch_raw7", "M16_equal"]
SIMPLE = {True: ("last", "ma3", "ma7", "ma30", "mtd", "mtd_05"), False: ("last", "ma7", "ma30", "mtd", "stack")}
MAIN = ("adapt_smooth", "fixed_share", "shock2")


def corrections(d: pd.DataFrame) -> pd.DataFrame:
    """고정 0.5 보정들과 충격 분해 예측. 이번 달 거래가 없으면 운영 그대로."""
    live, seen = d.item.isin(LIVE), d.seen.fillna(0) > 0
    for name, x in (("mtd_05", d.mtd_w), ("S_mtd", d.mtd), ("S_last", d["last"]), ("S_ma3", d.ma3), ("S_ma7", d.ma7)):
        d[name] = d.oper + 0.5 * (x - d.oper_now).where(live & seen, 0.0).fillna(0.0)
    return d


def load(out: Path, tag: str) -> pd.DataFrame:
    d = pd.read_parquet(out / f"adapt_{tag}.parquet")
    s = pd.read_parquet(out / f"shock_{tag}.parquet")
    d["date"], s["date"] = pd.to_datetime(d.date), pd.to_datetime(s.date)
    d = d.merge(s.astype({"month": str}), how="left", on=KEYS)
    d = corrections(d)
    for k in SHOCK:
        d[k] = d.oper + d["shift_" + k].where(d.seen.fillna(0) > 0, 0.0).fillna(0.0)
    return d


def table(d: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    e = pd.DataFrame({c: ape(d[c], d.actual) for c in cols if c in d}, index=d.index)
    g = pd.concat([d[by], e], axis=1).groupby(by)
    return g.mean().assign(n=g.size(), goals=d.groupby(by).goal.nunique()).reset_index()


def judge_one(job: tuple) -> list[pd.DataFrame]:
    item, k, g = job
    live, rows = item in LIVE, []
    methods = ADAPT + (SHOCK + ["mtd_05", "S_mtd", "S_last", "S_ma3", "S_ma7", "reanchor", "ma7"] if live else ["stack", "last"])
    methods = [m for m in methods if m in g]
    simple, period = tuple(s for s in SIMPLE[live] if s in g), LIVESTOCK if live else CROPS
    common = g[g.seen.fillna(0) > 0].dropna(subset=[*simple, "oper"])
    sets = {"common": common, "served": g.assign(**{c: g[c].fillna(g.oper) for c in {*methods, *simple}}),
            "early": common[common.s < 1 / 3], "middle": common[common.s.between(1 / 3, 2 / 3)], "late": common[common.s > 2 / 3],
            "day23": g[g.on == 23], "day28": g[g.on == 28]}
    if live:
        sets["definition_A"] = common[common.definition == "A"]
    for name, q in sets.items():
        rows.append(judge(q, methods, "oper", simple, MAIN if name == "common" and k == 1 else (), period, bundle="ADAPT", item=item, target=f"k{k}", sample=name))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()
    full = load(args.out, args.tag)
    full.to_parquet(args.out / f"scored_{args.tag}.parquet", index=False)
    d = full[full.actual.notna()]
    if args.tag == "main":
        with ProcessPoolExecutor() as pool:
            rows = [r for part in pool.map(judge_one, [(i, k, g) for (i, k), g in d.groupby(["item", "k"])]) for r in part]
        j = correct_many(pd.concat(rows, ignore_index=True).assign(target=lambda t: t.target + "_" + t["sample"]))
        j.loc[j.method.isin(SHOCK), "bundle"] = "SHOCK"
        j.to_csv(args.out / "judge_adapt.csv", index=False)
        show = j[(j.target == "k1_common") & j.method.isin([*MAIN, "S_last", "mtd_05", "bma", "stacking", "stack", "smooth_day", *SHOCK])]
        print(show[["item", "method", "n", "goals", "base_mape", "mape", "better_years", "years", "tail_change", "ci_low", "ci_high", "other_base", "other", "holm_p", "bh_q",
                    "best_simple", "best_simple_mape", "vs_simple_ci_low", "vs_simple_ci_high", "decision"]].round(3).to_string())
    cols = ["oper", "last", "ma3", "ma7", "ma14", "ma30", "mtd", "S_mtd", "mtd_05", "S_last", "S_ma3", "S_ma7", "reanchor", "stack", *ADAPT, *SHOCK]
    one = d[d.k == 1].assign(period=lambda t: np.select([t.goal <= "2016-12", t.goal <= "2021-12"], ["~2016", "2017-2021"], "2022~"), year=lambda t: t.goal.str[:4], origin_month=lambda t: t.month.str[5:])
    for name, by in {"day": ["item", "period", "on"], "year": ["item", "year"], "month": ["item", "origin_month"]}.items():
        table(one, by, cols).to_csv(args.out / f"asof_{name}_{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
