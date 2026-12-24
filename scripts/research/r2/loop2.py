"""2회차: 안 쓴 기간(2013~2016년) 확인, 운영 월 예측과 섞기, 창고 30일 사업자. 계획은 00_RESEARCH_PLAN.md의 덧붙임 1.

    python scripts/research/r2/loop2.py --data-dir data --r1 data/processed/research-r1 --out data/processed/research-r2
"""

from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import daily as D
import evaluate as E
import pandas as pd
import purchase as P
import short_term as S
from judge import ape, judge


def early(job: tuple[dict, str]) -> pd.DataFrame:
    days, target = job
    return S.run_target({i: S.frame(d, i, target) for i, d in days.items()}, target, 2013, 2016)


def unseen(data_dir: Path, judged: pd.DataFrame) -> pd.DataFrame:
    """L1. 통과한 후보를 2013~2016년에 그대로 돌린다. 배우는 자료가 2~5년뿐이라 본 시험보다 불리하다."""
    ok = judged[judged.decision == "PASS"]
    days = {i: D.load(data_dir, i) for i in D.SERIES}
    with ProcessPoolExecutor(4) as pool:
        d = pd.concat(pool.map(early, [(days, t) for t in ok.target.unique()]))
    rows = []
    for r in ok.itertuples():
        g = d[(d["item"] == r.item) & (d.target == r.target)].dropna(subset=["actual"])
        e = pd.DataFrame({"base": ape(g["last"], g.actual), "cand": ape(g[r.candidate], g.actual), "year": g.date.dt.year})
        y = e.groupby("year")[["base", "cand"]].mean()
        gain, wins = 1 - e.cand.mean() / e.base.mean(), int((y.cand < y.base).sum())
        rows.append({"item": r.item, "target": r.target, "candidate": r.candidate, "base": e.base.mean(), "mape": e.cand.mean(),
                     "relative_gain": gain, "better_years": wins, "years": len(y), "gain_2022": r.relative_gain,
                     "decision": "확인" if gain > 0 and wins >= 3 else "확인 안 됨"})
    return pd.DataFrame(rows)


def mixed(preds: pd.DataFrame, judged: pd.DataFrame, r1: Path) -> pd.DataFrame:
    """L2. 운영 월 예측과 일별 모델의 평균."""
    path = E.with_path(preds, r1)
    rows = []
    for (item, target), g in path.groupby(["item", "target"], sort=False):
        j = judged[(judged["item"] == item) & (judged.target == target)]
        best = j.loc[j["select"].idxmin(), "candidate"]
        g = g.assign(mix=(g.path + g[best]) / 2, daily=g[best])
        t = judge(g, target, ["mix"], base="path")
        more = judge(g, target, ["daily", "last"], base="path").set_index("candidate")
        t["daily"], t["last"], t["daily_model"] = more.confirm["daily"], more.confirm["last"], best
        beats = t.confirm.iloc[0] < min(t.daily.iloc[0], t["last"].iloc[0])
        if t.decision.iloc[0] == "PASS" and not beats:
            t["decision"] = "REJECT"
        rows.append(t.assign(item=item))
    return pd.concat(rows, ignore_index=True)


def longer_signal(data_dir: Path, out: Path) -> pd.DataFrame:
    """L3. 창고 30일 사업자가 30일 신호를 쓴다."""
    b = dataclasses.replace(P.BUSINESS[1], horizon=30)
    return P.judge(P.run(data_dir, out, (b,)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    preds, judged = pd.read_parquet(args.out / "short_term.parquet"), pd.read_csv(args.out / "judge_A.csv")
    for name, d in {"loop2_unseen": unseen(args.data_dir, judged), "loop2_mix": mixed(preds, judged, args.r1),
                    "loop2_purchase": longer_signal(args.data_dir, args.out)}.items():
        d.to_csv(args.out / f"{name}.csv", index=False)
        print(f"\n## {name}\n{d.round(3).to_string()}")


if __name__ == "__main__":
    main()
