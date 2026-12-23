"""품목 × 예측 기간 정확도 표, 운영 방식과의 비교, 경계 불연속, 유의성과 다중 비교 점검.

    python scripts/research/r2/evaluate.py --out data/processed/research-r2 --r1 data/processed/research-r1

short_term.parquet, next_month.parquet, judge_A.csv가 먼저 있어야 한다. 모델은 2017~2021년 1등, 정확도는 2022~2026년이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from judge import ape, judge, length, metrics
from scipy.stats import norm

CANDIDATES = ("season", "season_half", "ridge", "lgbm", "blend")
MONTHLY = {"bulb": "통마늘", "beef": "한우", "pork": "돼지", "onion": "양파", "clove": "깐마늘", "apple": "사과", "pear": "배"}
UPDATE_DAYS = (8, 15, 22, 28)


def dm_test(gain: np.ndarray, lag: int) -> tuple[float, float]:
    """Diebold-Mariano. 겹치는 기간만큼 자기상관을 감안한 분산을 쓴다. 음수면 후보가 낫다."""
    g = gain - gain.mean()
    n = len(g)
    lag = min(lag, n // 3)
    var = g @ g / n + 2 * sum((1 - k / (lag + 1)) * (g[k:] @ g[:-k]) / n for k in range(1, lag + 1))
    t = gain.mean() / np.sqrt(max(var, 1e-12) / n)
    return float(t), float(2 * norm.sf(abs(t)))


def holm(p: pd.Series) -> pd.Series:
    """여러 번 시험한 만큼 엄격하게 고친 p값(Holm)."""
    s = p.sort_values()
    adjusted = (s * np.arange(len(s), 0, -1)).cummax().clip(upper=1)
    return adjusted.reindex(p.index)


def matrix(preds: pd.DataFrame, judged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (item, target), g in preds.groupby(["item", "target"], sort=False):
        j = judged[(judged["item"] == item) & (judged.target == target)]
        best = j[j.challenger]
        name = best.candidate.iloc[0] if len(best) else "last"
        con = g[g.date.dt.year >= 2022]
        for role, m in (("baseline", "last"), ("challenger", name)):
            rows.append({"item": item, "target": target, "role": role, "model": m,
                         "decision": best.decision.iloc[0] if len(best) and role == "challenger" else "", **metrics(con, m)})
    return pd.DataFrame(rows)


def monthly_matrix(r1: Path) -> pd.DataFrame:
    """일별 자료가 없는 통마늘·한우·돼지까지, 운영하는 월 모델의 h달 뒤 정확도(2022~2026년)."""
    rows = []
    for f in ("crops_predictions.csv", "livestock_predictions.csv"):
        d = pd.read_csv(r1 / f)
        d = d[(d.year >= 2022) & d.actual.notna()]
        d["date"], d["last"] = pd.PeriodIndex(d.cut, freq="M").to_timestamp(how="end").normalize(), d.now
        for (item, h), g in d.groupby(["item", "h"]):
            if h in (1, 2, 3, 4, 6, 9, 12):
                rows.append({"item": item, "h": h, "model": "운영 월 모델", **metrics(g, "base")})
    return pd.DataFrame(rows)


def against_champion(n: pd.DataFrame) -> pd.DataFrame:
    """운영 값이 갓 갱신된 날(8, 15, 22, 28일 뒤 첫 조사일)만 골라 신선도 차이를 없앤 비교."""
    rows = []
    for item, g in n.dropna(subset=["champ", "actual"]).groupby("item"):
        first = [g[(g.date.dt.day >= d) & (g.date.dt.day < d + 6)].groupby(g.date.dt.to_period("M")).head(1) for d in UPDATE_DAYS]
        fresh = pd.concat(first).drop_duplicates("date").sort_values("date")
        for scope, x in (("모든 조사일", g), ("갱신한 날만", fresh)):
            names = ["last", *CANDIDATES] + (["champ_w"] if x.champ_w.notna().any() else [])
            j = judge(x, "next_month", names, base="champ")
            rows.append(j.assign(item=item, scope=scope))
    return pd.concat(rows, ignore_index=True)


def with_path(preds: pd.DataFrame, r1: Path) -> pd.DataFrame:
    """30일보다 먼 날짜 예측에, 그날 알 수 있던 목표 달의 운영 월 예측(지난달까지의 가격으로 만든 것)을 path로 붙인다."""
    c = pd.read_csv(r1 / "crops_predictions.csv")
    c["item"] = c["item"].replace({"clove": "garlic"})
    c["cut"], c["goal"] = pd.PeriodIndex(c.cut, freq="M"), pd.PeriodIndex(c.month, freq="M")
    c = c.drop_duplicates(["item", "cut", "goal"], keep="last")
    rows = []
    for (item, target), g in preds[preds.target.str.startswith("d")].groupby(["item", "target"], sort=False):
        if length(target) < 30:
            continue
        g = g.dropna(subset=["actual"]).assign(cut=lambda x: x.date.dt.to_period("M") - 1,
                                               goal=lambda x: (x.date + pd.Timedelta(days=length(target))).dt.to_period("M"))  # noqa: B023
        g = g.merge(c[c["item"] == item][["cut", "goal", "base"]].rename(columns={"base": "path"}), on=["cut", "goal"])
        # 다른 품종으로 예측하는 달(사과 8~10월, 배 8월)은 후지·신고 가격과 견줄 수 없다
        g = g[~g.goal.dt.month.isin({"apple": (8, 9, 10), "pear": (8,)}.get(item, ()))]
        if len(g) and g.date.dt.year.min() <= 2021 and g.date.dt.year.max() >= 2026:
            rows.append(g)
    return pd.concat(rows, ignore_index=True)


def against_path(preds: pd.DataFrame, r1: Path) -> pd.DataFrame:
    return pd.concat([judge(g, t, ["last", *CANDIDATES], base="path").assign(item=i)
                      for (i, t), g in with_path(preds, r1).groupby(["item", "target"], sort=False)], ignore_index=True)


def jumps(preds: pd.DataFrame, judged: pd.DataFrame) -> pd.DataFrame:
    """기간마다 다른 모델을 고르면 이웃 기간의 예측이 튀는지. 실제 가격이 그 사이 움직인 크기와 견준다."""
    order = [f"d{h}" for h in (1, 3, 7, 14, 21, 30, 60, 90)]
    rows = []
    for item, g in preds[preds.target.isin(order)].groupby("item"):
        path, real = {}, {}
        for t in order:
            j = judged[(judged["item"] == item) & (judged.target == t)]
            ok = j[j.decision == "PASS"]
            x = g[g.target == t].set_index("date")
            path[t], real[t] = x[ok.candidate.iloc[0] if len(ok) else "last"], x.actual
        path, real = pd.DataFrame(path), pd.DataFrame(real)
        for a, b in zip(order, order[1:]):
            said, moved = (path[b] - path[a]).abs().dropna() * 100, (real[b] - real[a]).abs().dropna() * 100
            rows.append({"item": item, "from": a, "to": b, "said_mean": said.mean(), "said_max": said.max(), "moved_mean": moved.mean(),
                         "moved_p95": moved.quantile(0.95), "too_big_pct": (said > moved.quantile(0.95)).mean() * 100})
    return pd.DataFrame(rows)


def significance(preds: pd.DataFrame, judged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in judged[judged.challenger].itertuples():
        g = preds[(preds["item"] == r.item) & (preds.target == r.target) & (preds.date.dt.year >= 2022)].dropna(subset=["actual"]).sort_values("date")
        t, p = dm_test(ape(g[r.candidate], g.actual) - ape(g["last"], g.actual), int(length(r.target) * 5 / 7) + 1)
        rows.append({"item": r.item, "target": r.target, "candidate": r.candidate, "relative_gain": r.relative_gain, "decision": r.decision,
                     "dm": t, "p": p})
    d = pd.DataFrame(rows)
    d["p_holm"] = holm(d.p)
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    args = parser.parse_args()
    preds, judged = pd.read_parquet(args.out / "short_term.parquet"), pd.read_csv(args.out / "judge_A.csv")
    for name, d in {"matrix_daily": matrix(preds, judged), "matrix_monthly": monthly_matrix(args.r1),
                    "champion": against_champion(pd.read_parquet(args.out / "next_month.parquet")),
                    "path": against_path(preds, args.r1),
                    "jumps": jumps(preds, judged), "significance": significance(preds, judged)}.items():
        d.to_csv(args.out / f"{name}.csv", index=False)
        print(f"\n## {name}\n{d.round(3).to_string()}")


if __name__ == "__main__":
    main()
