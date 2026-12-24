"""R3-DIR: 1차 월별 방향 확률이 계절 규칙보다 더 아는지 같은 예측에서 견준다. 계획은 RESEARCH_PLAN_R3.md.

    python scripts/research/r3/direction_value.py --r1 data/processed/research-r1 --out data/processed/research-r3

방향은 예측한 때의 현재 가격(마지막으로 발표된 달의 평균)에서 목표 달 평균까지의 로그 변화다. ±0.03 안이면 보합(정확히 0도 보합).
모든 비교 방법은 그 예측 시점까지 결과가 나온 예측만 쓴다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parents[1]))
import common  # noqa: E402

FROM = common.SELECT[0]
CLASSES = ("down", "flat", "up")
NAMES = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
RULES = ("model", "season_rule", "most_common", "always_flat", "keep_last_move", "same_time_last_year")
BIG = np.log(1.10)  # 급등락: 현재 가격에서 10% 넘게 움직인 달


def split(v) -> np.ndarray:
    v = np.asarray(v, float)
    return np.where(v > common.FLAT, 2, np.where(v < -common.FLAT, 0, 1))


def rate(k: np.ndarray, every: np.ndarray, weight: float = 3) -> np.ndarray:
    """지난 결과의 비율. weight번만큼 전체 비율을 섞어 0이나 1이 되지 않게 한다."""
    n = np.bincount(k, minlength=3)
    return (n + weight * every) / (n.sum() + weight)


def table(df: pd.DataFrame) -> pd.DataFrame:
    """예측 하나마다 모델 확률, 여러 단순 규칙이 말한 방향, 계절 확률, 실제 방향."""
    df = df.dropna(subset=["actual", "base"]).assign(e=lambda d: d.actual - d.base)
    key = df.get("stored", pd.Series(False, df.index)).astype(int) * 2 + (df.h > 3).astype(int)
    to, cut = (pd.PeriodIndex(df[c], freq="M") for c in ("month", "cut"))
    df = df.assign(goal=to, at=cut, truth=split(df.actual - df.now), move=df.actual - df.now)
    price = df.drop_duplicates("at").set_index("at").now.sort_index()  # 달마다의 현재 가격(로그)
    rows = []
    for c in cut[df.year >= FROM].unique():
        known = to <= c  # 그 달까지 실제 값이 나온 예측
        every = np.bincount(df.truth[known], minlength=3) / max(known.sum(), 1)
        last_move = price.get(c, np.nan) - price.get(c - 1, np.nan)
        for k in key.unique():
            p, n = known & (key == k), (cut == c) & (key == k) & (df.year >= FROM)
            e = df.e[p].to_numpy()
            for r in df[n].itertuples():
                prob = np.bincount(split(r.base - r.now + e), minlength=3) / len(e)
                past = df[known & (df.goal.dt.month == r.goal.month) & (df.h == r.h)]
                season = rate(past.truth.to_numpy(), every) if len(past) else every
                yoy = price.get(r.goal - 12, np.nan) - price.get(c - 12, np.nan)
                rows.append({
                    "cut": r.at, "goal": r.goal, "h": r.h, "year": r.year, "move": r.move, "truth": r.truth,
                    **{f"p_{name}": prob[j] for j, name in enumerate(CLASSES)},
                    **{f"s_{name}": season[j] for j, name in enumerate(CLASSES)},
                    "model": prob.argmax(), "confidence": prob.max(),
                    "season_rule": np.bincount(past.truth, minlength=3).argmax() if len(past) >= 3 else -1,
                    "season_confidence": season.max(), "season_n": len(past),
                    "most_common": every.argmax(), "always_flat": 1,
                    "keep_last_move": split(last_move)[()] if np.isfinite(last_move) else -1,
                    "same_time_last_year": split(yoy)[()] if np.isfinite(yoy) else -1})
    return pd.DataFrame(rows)


def brier(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    return ((p - np.eye(3)[k]) ** 2).sum(axis=1)


def block_ci(d: pd.DataFrame, value: np.ndarray, draws: int = 4000, level: float = 0.90) -> tuple[float, float]:
    """목표 달을 통째로 다시 뽑은 평균의 구간. 같은 달을 여러 번 맞힌 예측의 상관을 반영한다."""
    g = pd.DataFrame({"b": d.goal.astype(str).to_numpy(), "v": value}).groupby("b").v.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(len(g), size=(draws, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, (1 + level) / 2))


def compare(d: pd.DataFrame, item: str, scope: str) -> dict:
    """같은 예측에서 모델과 계절 규칙을 짝지어 견준다. 계절 규칙이 없는(과거 3번 미만) 예측은 뺀다."""
    d = d[d.season_rule >= 0]
    if d.empty:
        return {"item": item, "scope": scope, "n": 0}
    k = d.truth.to_numpy()
    m, s = (d.model == d.truth).to_numpy(), (d.season_rule == d.truth).to_numpy()
    pm, ps = d[[f"p_{c}" for c in CLASSES]].to_numpy(), d[[f"s_{c}" for c in CLASSES]].to_numpy()
    bm, bs = brier(pm, k), brier(ps, k)
    lm, ls_ = (-np.log(np.clip(p[np.arange(len(k)), k], 1e-3, 1)) for p in (pm, ps))
    low, high = block_ci(d, bs - bm)
    differ = (d.model != d.season_rule).to_numpy()
    only_m, only_s = int((m & ~s).sum()), int((~m & s).sum())
    months = d.assign(m=m, s=s).groupby("goal")[["m", "s"]].mean()
    a_low, a_high = block_ci(d, m.astype(float) - s.astype(float), level=0.95)
    dm = m[differ]
    row = {"item": item, "name": NAMES.get(item, item), "scope": scope, "n": len(d), "goal_months": d.goal.nunique(),
           "model_right": int(m.sum()), "season_right": int(s.sum()), "model_acc": m.mean() * 100, "season_acc": s.mean() * 100,
           "both_right": int((m & s).sum()), "model_only": only_m, "season_only": only_s, "both_wrong": int((~m & ~s).sum()),
           "disagree": int(differ.sum()), "disagree_model_acc": dm.mean() * 100 if differ.any() else np.nan,
           "disagree_season_acc": s[differ].mean() * 100 if differ.any() else np.nan,
           "mcnemar_p": binomtest(only_m, only_m + only_s, 0.5).pvalue if only_m + only_s else np.nan,
           "acc_gap_pp": (m.mean() - s.mean()) * 100, "acc_gap_low95": a_low * 100, "acc_gap_high95": a_high * 100,
           "acc_by_month_model": months.m.mean() * 100, "acc_by_month_season": months.s.mean() * 100,
           "brier_model": bm.mean(), "brier_season": bs.mean(), "bss_vs_season": 1 - bm.mean() / bs.mean(),
           "brier_gain_low90": low, "brier_gain_high90": high, "logloss_model": lm.mean(), "logloss_season": ls_.mean(),
           "logloss_gain": ls_.mean() - lm.mean(), "mean_abs_move_pct": (np.exp(d.move.abs()) - 1).mean() * 100}
    if differ.sum() >= 5:
        w = d[differ].assign(r=dm).groupby("goal").r.mean()  # 목표 달 하나를 한 표로 센 95% 구간
        q, n, z = w.mean(), len(w), 1.96
        mid, half = (q + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(q * (1 - q) / n + z * z / 4 / n / n) / (1 + z * z / n)
        row |= {"disagree_months": n, "disagree_low95": (mid - half) * 100, "disagree_high95": (mid + half) * 100}
    for name in RULES[2:]:
        ok = (d[name] >= 0).to_numpy()
        row[f"{name}_acc"] = (d[name].to_numpy()[ok] == k[ok]).mean() * 100 if ok.any() else np.nan
    row["knows_more"] = bool(low > 0 and row.get("disagree_low95", 0) > 50)  # 계획에 미리 적은 조건
    return row


def scopes(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"all": d, "next_calendar_month(h=2)": d[d.h == 2], "h1-3": d[d.h <= 3], "h4-6": d[d.h.between(4, 6)], "h7+": d[d.h >= 7],
            "A same direction": d[d.model == d.season_rule], "B different direction": d[(d.model != d.season_rule) & (d.season_rule >= 0)],
            "C confidence>=0.7": d[d.confidence >= 0.7], "C' confidence>0.7 & h=2": d[(d.confidence >= 0.7) & (d.h == 2)],
            "D confidence>=0.8": d[d.confidence >= 0.8], "E big move(>10%)": d[d.move.abs() > BIG],
            "F season broken": d[(d.season_rule >= 0) & (d.season_rule != d.truth)],
            "2017-2021": d[d.year <= 2021], "2022-2026": d[d.year >= 2022]}


def coverage_risk(d: pd.DataFrame, item: str) -> pd.DataFrame:
    """확신 문턱마다: 신호가 나온 비율, 모델과 계절 규칙의 적중률, 그리고 계절 확률로 같은 수만큼 골랐을 때의 적중률."""
    d = d[d.season_rule >= 0]
    m, s = (d.model == d.truth).to_numpy(), (d.season_rule == d.truth).to_numpy()
    order = np.argsort(-d.season_confidence.to_numpy(), kind="stable")
    rows = []
    for least in (0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        on = (d.confidence >= least).to_numpy()
        if not on.any():
            continue
        top = order[:on.sum()]  # 계절 확률이 높은 순으로 같은 수
        rows.append({"item": item, "least": least, "signals": int(on.sum()), "coverage_pct": on.mean() * 100,
                     "model_acc": m[on].mean() * 100, "season_rule_same_signals": s[on].mean() * 100,
                     "season_selected_acc": s[top].mean() * 100, "base_acc_all": m.mean() * 100,
                     "selection_lift_pp": (m[on].mean() - m.mean()) * 100,
                     "lift_over_season_selection_pp": (m[on].mean() - s[top].mean()) * 100,
                     "mean_abs_move_pct": (np.exp(d.move.abs().to_numpy()[on]) - 1).mean() * 100, "goal_months": d.goal[on].nunique()})
    return pd.DataFrame(rows)


def calibration(d: pd.DataFrame, item: str) -> pd.DataFrame:
    rows = []
    for name, top, right in (("model", d.confidence, d.model == d.truth), ("season", d.season_confidence, d.season_rule == d.truth)):
        d2 = pd.DataFrame({"top": top, "right": right})[d.season_rule >= 0]
        bins = pd.cut(d2.top, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001], right=False)
        g = d2.groupby(bins, observed=True).agg(n=("right", "size"), stated=("top", "mean"), right=("right", "mean"))
        ece = float((g.n / g.n.sum() * (g.stated - g.right).abs()).sum())
        rows.append(g.reset_index().assign(item=item, method=name, ece=ece, bin=lambda x: x.top.astype(str)).drop(columns="top"))
    return pd.concat(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    preds, value, curve, calib, yearly = [], [], [], [], []
    for f in ("crops_predictions.csv", "livestock_predictions.csv"):
        for item, g in pd.read_csv(args.r1 / f).groupby("item", sort=False):
            d = table(g)
            preds.append(d.assign(item=item))
            value += [compare(x, item, name) for name, x in scopes(d).items()]
            curve.append(coverage_risk(d, item))
            calib.append(calibration(d, item))
            yearly += [compare(x, item, str(y)) for y, x in d.groupby("year")]
    p = pd.concat(preds, ignore_index=True)
    word = dict(enumerate(CLASSES)) | {-1: ""}
    out = p.assign(**{c: p[c].map(word) for c in ("truth", *RULES)}, name=p["item"].map(NAMES),
                   model_right=p.model == p.truth, season_right=p.season_rule == p.truth)
    cols = ["item", "name", "cut", "goal", "h", "year", "move", "truth", "p_down", "p_flat", "p_up", "model", "confidence", "model_right"]
    out[cols].round(4).to_csv(args.out / "direction_predictions.csv", index=False)
    base = ["item", "name", "cut", "goal", "h", "truth", "s_down", "s_flat", "s_up", "season_rule", "season_confidence", "season_n",
            "season_right", "most_common", "always_flat", "keep_last_move", "same_time_last_year"]
    out[base].round(4).to_csv(args.out / "seasonal_baseline_predictions.csv", index=False)
    v = pd.DataFrame(value)
    v.round(4).to_csv(args.out / "direction_value.csv", index=False)
    pd.DataFrame(yearly).round(4).to_csv(args.out / "direction_value_yearly.csv", index=False)
    pd.concat(curve).round(3).to_csv(args.out / "direction_coverage_risk.csv", index=False)
    pd.concat(calib).round(4).to_csv(args.out / "direction_calibration.csv", index=False)
    show = ["item", "scope", "n", "goal_months", "model_acc", "season_acc", "model_only", "season_only", "disagree", "disagree_model_acc",
            "mcnemar_p", "bss_vs_season", "brier_gain_low90", "brier_gain_high90", "knows_more"]
    pd.set_option("display.width", 250)
    print(v[v.scope.isin(("all", "next_calendar_month(h=2)", "C confidence>=0.7", "C' confidence>0.7 & h=2", "B different direction"))][show].round(3).to_string())
    print(pd.concat(curve)[lambda x: x["item"] == "pork"].round(1).to_string())


if __name__ == "__main__":
    main()
