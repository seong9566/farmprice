"""R6-REV: 운영 예측이 달마다 고쳐진 이력으로 다음 오차를 줄일 수 있는지 본다(일곱 품목, 1~6달 앞).

    python scripts/research/r6/rev6.py --r4 <4차 결과> --out out/r6    # 약 20초

4차 base_monthly.parquet의 복원 예측을 쓴다. 실제로 기록된 예측(2026-12~)은 정답이 없어 여기 들어오지 않는다.
같은 목표 달을 한 달 전, 두 달 전에 본 예측과의 차이가 수정(revision)이다. 정답은 목표 달 다음 달 3일에 나오므로 cut(마지막 공식 월)까지의 목표 달만 배운다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from judge6 import CROPS, LIVESTOCK, ape, correct_many, judge

AHEAD, PRIOR = range(1, 7), 48.0
X = {"rev_corr": ["rev", "bias"], "rev_only": ["rev"], "bias_only": ["bias"], "rev_rich": ["rev", "bias", "momentum", "accel", "gap"]}


def features(d: pd.DataFrame) -> pd.DataFrame:
    """cut 때 아는 것만: 최근 수정, 석 달 수정의 합과 가속, 방향 일관성, 최근 석 달 편향, 앞뒤 거리 예측의 벌어짐."""
    d = d.assign(cut=pd.PeriodIndex(d.cut, freq="M"), goal=pd.PeriodIndex(d.month, freq="M"))
    f = d.set_index(["cut", "goal"]).oper
    back = lambda i: f.reindex(pd.MultiIndex.from_arrays([d.cut - i, d.goal])).to_numpy()
    p1, p2, p3 = back(1), back(2), back(3)
    d["rev"], d["momentum"] = d.oper - p1, d.oper - p3
    d["accel"] = d.rev - (p1 - p2)
    d["consistent"] = np.sign(d.rev) == np.sign(p1 - p2)
    d["spread"] = np.nanstd(np.c_[d.oper, p1, p2], axis=1)
    err = (d.actual - d.oper).set_axis(pd.MultiIndex.from_arrays([d.h, d.goal]))
    past = [err.reindex(pd.MultiIndex.from_arrays([d.h, d.cut - i])).to_numpy() for i in range(3)]  # 목표 달이 cut 이하
    d["bias"] = pd.DataFrame(past).mean().to_numpy()
    d["previous_error"] = past[0]
    d["gap"] = d.oper - f.reindex(pd.MultiIndex.from_arrays([d.cut, d.cut + 6])).to_numpy()  # 가까운 예측 - 여섯 달 뒤 예측
    return d[d.h.isin(AHEAD)].copy()


def learn(d: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """거리마다 그때까지 나온 정답으로만 배운 보정. 48달치 무게로 0 쪽으로 당긴다."""
    x = d[cols].fillna(0.0).to_numpy()
    y = (d.actual - d.oper).to_numpy()
    cut, goal = d.cut.astype("int64").to_numpy(), d.goal.astype("int64").to_numpy()
    out, beta = np.zeros(len(d)), np.zeros((len(d), len(cols)))
    for i in range(len(d)):
        use = (goal <= cut[i]) & ~np.isnan(y)
        if use.sum() >= 24:
            a = x[use]
            scale = a.std(axis=0) + 1e-9
            z = a / scale
            b = np.linalg.solve(z.T @ z + PRIOR * np.eye(len(cols)), z.T @ y[use]) / scale
            out[i], beta[i] = x[i] @ b, b
    return out, beta


def nordhaus(g: pd.DataFrame, x: str) -> dict:
    """오차 = a + b·x. b가 0이 아니면 예측이 정보를 다 쓰지 못한 것이다. 겹치는 목표를 HAC로 다룬다."""
    q = g.dropna(subset=["actual", "oper", x])
    r = sm.OLS(q.actual - q.oper, sm.add_constant(q[x])).fit(cov_type="HAC", cov_kwds={"maxlags": int(q.h.iloc[0]) + 3})
    return {"signal": x, "beta": r.params[x], "p": r.pvalues[x], "r2": r.rsquared, "n": len(q)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r4", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = pd.read_parquet(args.r4 / "base_monthly.parquet")
    parts, tests, scores = [], [], []
    for item, g in base.groupby("series"):
        d = features(g)
        for h, q in d.groupby("h"):
            q = q.sort_values("cut").copy()
            for name, cols in X.items():
                shift, beta = learn(q, cols)
                q[name] = q.oper + shift
                if name == "rev_corr":
                    q[["b_rev", "b_bias"]] = beta
            parts.append(q)
            tests += [{"item": item, "h": h, **nordhaus(q, x)} for x in ("rev", "momentum", "bias", "previous_error", "gap") if (h, x) != (6, "gap")]
        d = pd.concat(parts[-len(AHEAD):]).assign(item=item, month=lambda t: t.cut.astype(str), goal=lambda t: t.goal.astype(str))
        d = d.dropna(subset=["rev"])
        period = LIVESTOCK if item in ("pork", "beef") else CROPS
        for target, q in [("h1-6", d), *((f"h{h}", d[d.h == h]) for h in AHEAD)]:
            simple = tuple(c for c in ("last", "normal", "last_year") if q[c].notna().mean() > 0.95)
            scores.append(judge(q, list(X), "oper", simple, ("rev_corr",) if target == "h1-6" else (), period, lag=6, bundle="REV", item=item, target=target))
    full = pd.concat([p.assign(item=p.series) for p in parts])
    full.assign(cut=full.cut.astype(str), goal=full.goal.astype(str)).drop(columns=["month", "series"]).to_csv(args.out / "forecast_revisions.csv", index=False)
    t = pd.DataFrame(tests)
    t.to_csv(args.out / "revision_tests.csv", index=False)
    # 다섯 질문의 표: 수정이 크거나 방향이 이어질 때 오차가 큰가
    known = full.dropna(subset=["actual", "rev"]).assign(e=lambda q: ape(q.oper, q.actual))
    known["big"] = known.rev.abs() > known.groupby(["item", "h"]).rev.transform(lambda r: r.abs().median())
    known["wide"] = known.spread > known.groupby(["item", "h"]).spread.transform("median")
    ask = known.groupby("item").apply(lambda q: pd.Series({
        "error_after_big_revision": q.e[q.big].mean(), "error_after_small_revision": q.e[~q.big].mean(), "error_same_direction": q.e[q.consistent].mean(),
        "error_mixed_direction": q.e[~q.consistent].mean(), "error_wide_dispersion": q.e[q.wide].mean(), "error_narrow_dispersion": q.e[~q.wide].mean(),
        "sign_hit": (np.sign(q.rev) == np.sign(q.actual - q.oper)).mean() * 100}))
    ask.to_csv(args.out / "revision_questions.csv")
    j = correct_many(pd.concat(scores, ignore_index=True))
    j.to_csv(args.out / "judge_rev.csv", index=False)
    print(j[j.target == "h1-6"][["item", "method", "n", "base_mape", "mape", "better_years", "years", "ci_low", "ci_high", "other_base", "other", "decision", "holm_p", "bh_q", "best_simple", "best_simple_mape"]].round(3).to_string())
    print(t.pivot_table(index=["item", "signal"], columns="h", values="p").round(3).to_string())
    print(t.pivot_table(index=["item", "signal"], columns="h", values="beta").round(2).to_string())
    print(ask.round(2).to_string())


if __name__ == "__main__":
    main()
