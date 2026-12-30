"""R6-UNC: 다음 달 예측의 범위, 상승 확률, 급등락, 큰 오차.

    python scripts/research/r6/unc6.py --out out/r6      # 약 1분. interval_predictions.csv, calibration.csv, direction.csv, reliability6.csv, surge_crash.csv, large_errors.csv

그날까지 정답이 공개된 목표 달의 오차만 쓴다. 폭을 고치는 되먹임(ACI)은 목표 달마다 한 번이다.
같은 달의 여러 날은 한 표본으로 센다. 주 후보는 한우 80%의 aci_scaled 하나(RESEARCH_PLAN_R6.md 3.G)이고 기준은 5차의 고정 폭이다.
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from judge6 import ape
from statsmodels.tools.sm_exceptions import IterationLimitWarning

warnings.simplefilter("ignore", IterationLimitWarning)
LEVELS, GAMMA, MIN_MONTHS = (0.5, 0.8, 0.9, 0.95), 0.05, 24
METHODS = ("fixed", "rolling24", "recency", "aci", "scaled", "aci_scaled", "season_asym", "cqr", "hier_scaled")
CENTERS = ("oper", "adapt_smooth", "S_last")
PERIODS = {"~2016": ("2013-01", "2016-12"), "2017-2022.07": ("2017-01", "2022-07"), "2022.08~": ("2022-08", "2026-11")}


def wquantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    i = np.argsort(v)
    c = np.cumsum(w[i])
    return float(v[i][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])


def volatility(g: pd.DataFrame) -> pd.Series:
    """지난달까지 공식 월 가격의 최근 12달 변화율 표준편차. 다섯 해 중앙값의 절반~두 배로 묶는다."""
    s = g.drop_duplicates("month").set_index("month").month_last.astype(float)
    v = s.diff().rolling(12, min_periods=6).std()
    mid = v.rolling(60, min_periods=6).median()
    return v.clip(0.5 * mid, 2 * mid)


def intervals(g: pd.DataFrame, center: str, pool: pd.DataFrame | None = None) -> pd.DataFrame:
    """한 품목·한 중심. 방법×수준마다 아래·위 폭(로그)을 붙인다."""
    g = g.sort_values(["month", "on"], ignore_index=True)
    month, goal = (pd.PeriodIndex(g[c], freq="M").astype("int64").to_numpy() for c in ("month", "goal"))
    err, vol = (g.actual - g[center]).to_numpy(float), g.sigma.to_numpy(float)
    ae, z = np.abs(err), np.abs(err) / vol
    half = (pd.PeriodIndex(g.goal, freq="M").month.to_numpy() - 1) // 6
    x = sm.add_constant(np.column_stack([vol, g.s.fillna(0), np.abs(g.ma7 - g.oper_now).fillna(0)]).astype(float))
    lo = {(m, q): np.full(len(g), np.nan) for m in METHODS for q in LEVELS}
    hi = {k: v.copy() for k, v in lo.items()}
    level = {(m, q): q for m in ("aci", "aci_scaled") for q in LEVELS}
    done_goal, beta = set(), {}
    key = month * 2 + (g.on.to_numpy() >= 3)
    for k in np.unique(key):
        now, m = key == k, k // 2
        known = np.isfinite(err) & np.isfinite(vol) & (goal <= m - 1 - (k % 2 == 0))
        for past in np.unique(goal[known]):  # 새로 공개된 달마다 한 번 되먹임
            if past not in done_goal:
                done_goal.add(past)
                r = known & (goal == past)
                for name, q in list(level):
                    inside = np.where(np.isfinite(hi[name, q][r]), (err[r] <= hi[name, q][r]) & (err[r] >= -lo[name, q][r]), np.nan)
                    if np.isfinite(inside).any():
                        level[name, q] = float(np.clip(level[name, q] + GAMMA * (q - np.nanmean(inside)), 0.05, 0.995))
        use = known & (month >= m - 60)
        if len(np.unique(goal[use])) < MIN_MONTHS or not np.isfinite(vol[now]).all():
            continue
        v, near, w = vol[now], use & (month >= m - 24), 0.97 ** (m - month[use])
        same = use & (half == half[now][0])
        if pool is not None:
            p = pool[(pool.goal_n <= m - 1 - (k % 2 == 0)) & (pool.goal_n >= m - 60)].z.to_numpy()
        fit = use & (month < m - 24)
        for q in LEVELS:
            both = {"fixed": np.quantile(ae[use], q), "rolling24": np.quantile(ae[near], q) if near.any() else np.nan, "recency": wquantile(ae[use], w, q),
                    "aci": np.quantile(ae[use], level["aci", q]), "scaled": np.quantile(z[use], q) * v, "aci_scaled": np.quantile(z[use], level["aci_scaled", q]) * v}
            if pool is not None:
                both["hier_scaled"] = np.quantile(p, q) * v
            if len(np.unique(goal[fit])) >= MIN_MONTHS and near.any():  # 앞 창에서 분위 회귀, 뒤 24달에서 등각 보정
                if (m // 12, q) not in beta:
                    beta[m // 12, q] = sm.QuantReg(ae[fit][::5], x[fit][::5]).fit(q=q, max_iter=300).params
                b = beta[m // 12, q]
                both["cqr"] = np.maximum(x[now] @ b + np.quantile(ae[near] - x[near] @ b, q), 1e-3)
            for name, width in both.items():
                lo[name, q][now] = hi[name, q][now] = width
            if same.any():
                lo["season_asym", q][now], hi["season_asym", q][now] = max(-np.quantile(err[same], (1 - q) / 2), 1e-3), max(np.quantile(err[same], (1 + q) / 2), 1e-3)
    out = [g[["item", "month", "on", "goal", "s", "actual", "sigma"]].assign(center=center, forecast=g[center], method=name, level=q, low=g[center] - lo[name, q], high=g[center] + hi[name, q]) for name, q in lo]
    return pd.concat(out).dropna(subset=["low"])


def calibration(t: pd.DataFrame) -> pd.DataFrame:
    t = t.dropna(subset=["actual"])
    a = 1 - t.level
    inside = (t.actual >= t.low) & (t.actual <= t.high)
    miss = (t.low - t.actual).clip(lower=0) + (t.actual - t.high).clip(lower=0)
    pin = lambda q, f: np.maximum(q * (t.actual - f), (q - 1) * (t.actual - f))
    t = t.assign(coverage=inside * 100.0, above=(t.actual > t.high) * 100.0, below=(t.actual < t.low) * 100.0, width_pct=(np.exp(t.high - t.low) - 1) * 100,
                 interval_score=((t.high - t.low) + 2 / a * miss) * 100, pinball=(pin(a / 2, t.low) + pin(1 - a / 2, t.high)) / 2 * 100, abs_error=(t.actual - t.forecast).abs() * 100)
    rows = []
    for name, (lo, hi) in PERIODS.items():
        q = t[t.goal.between(lo, hi)]
        month = q.groupby(["item", "center", "method", "level", "goal"])[["coverage", "above", "below", "width_pct", "interval_score", "pinball", "abs_error"]].mean()  # 달이 표본 단위다
        r = month.groupby(level=[0, 1, 2, 3]).mean().assign(goals=month.groupby(level=[0, 1, 2, 3]).size(), period=name)
        rows.append(r.reset_index())
    r = pd.concat(rows)
    # WIS: 중앙값의 절대 오차와 네 구간 점수의 가중 평균
    r["part"] = (1 - r.level) / 2 * r.interval_score
    wis = r.groupby(["item", "center", "method", "period"]).agg(part=("part", "sum"), mid=("abs_error", "first"), k=("level", "size")).reset_index()
    wis["wis"] = (0.5 * wis.mid + wis.part) / (wis.k + 0.5)
    return r.drop(columns="part").merge(wis[["item", "center", "method", "period", "wis"]], on=["item", "center", "method", "period"])


def probabilities(g: pd.DataFrame, center: str) -> pd.DataFrame:
    """지금 가격(최근 7일 평균)보다 다음 달 평균이 오를 확률, 급등·급락 확률. 척도로 나눈 지난 오차를 표본으로 쓴다."""
    g = g[g.ma7.notna() & (g.seen.fillna(0) > 0)].sort_values(["month", "on"], ignore_index=True)
    month, goal = (pd.PeriodIndex(g[c], freq="M").astype("int64").to_numpy() for c in ("month", "goal"))
    err, vol = (g.actual - g[center]).to_numpy(float), g.sigma.to_numpy(float)
    move, cal = (g.actual - g.ma7).to_numpy(float), pd.PeriodIndex(g.goal, freq="M").month.to_numpy()
    out = np.full((len(g), 8), np.nan)
    key = month * 2 + (g.on.to_numpy() >= 3)
    for k in np.unique(key):
        now, m = np.flatnonzero(key == k), k // 2
        known = np.isfinite(err) & np.isfinite(vol) & (goal <= m - 1 - (k % 2 == 0))
        if len(np.unique(goal[known])) < 36:
            continue
        up, down = np.quantile(move[known], 0.9), np.quantile(move[known], 0.1)
        use = known & (month >= m - 60)
        z = err[use] / vol[use]
        same = known & (cal == cal[now[0]])
        n = len(np.unique(goal[same]))
        w = n / (n + 3)  # 같은 달 표본이 적으면 전체 비율 쪽으로 당긴다
        rate = [w * f(move[same]).mean() + (1 - w) * f(move[known]).mean() if same.any() else f(move[known]).mean() for f in (lambda v: v > 0, lambda v, up=up: v >= up, lambda v, down=down: v <= down)]
        for i in now:
            f = g[center].iat[i] + z * vol[i] - g.ma7.iat[i]
            out[i] = [(f > 0).mean(), (f >= up).mean(), (f <= down).mean(), *rate, up, down]
    names = ["p_up", "p_surge", "p_crash", "base_up", "base_surge", "base_crash", "surge_at", "crash_at"]
    return g[["item", "month", "on", "goal", "s", "ma7", "actual"]].assign(center=center, forecast=g[center], season_forecast=g.season, move=move, **dict(zip(names, out.T, strict=True))).dropna(subset=["p_up"])


def work(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    g, center, pool = job
    return intervals(g, center, pool), probabilities(g, center)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # 축산은 빈 구간까지 이은 표를 쓴다. 안 그러면 2022-08 뒤 보정 예측의 60~70%가 운영과 같아진다
    d = pd.concat([pd.read_parquet(args.out / "scored_main.parquet").query("item not in ('pork', 'beef')"), pd.read_parquet(args.out / "scored_holdout.parquet")], ignore_index=True)
    d = d[(d.k == 1) & d.oper.notna()].copy()
    crop = ~d["item"].isin(["pork", "beef"])
    d.loc[crop, "S_last"] = d.loc[crop, "stack"].fillna(d.oper)  # 농산물의 셋째 중심은 4차 stack
    d["sigma"] = np.nan
    for item, g in d.groupby("item"):
        d.loc[g.index, "sigma"] = g.month.map(volatility(g)).astype(float)
    jobs = []
    for center in CENTERS:
        live = d[d["item"].isin(["pork", "beef"])]
        pool = pd.DataFrame({"goal_n": pd.PeriodIndex(live.goal, freq="M").astype("int64"), "z": ((live.actual - live[center]).abs() / live.sigma).to_numpy()}).dropna()
        jobs += [(g, center, pool if item in ("pork", "beef") else None) for item, g in d.groupby("item")]
    with ProcessPoolExecutor() as ex:
        done = list(ex.map(work, jobs))
    t = pd.concat([a for a, _ in done], ignore_index=True)
    t.to_parquet(args.out / "interval_predictions.parquet", index=False)
    c = calibration(t)
    c.to_csv(args.out / "calibration.csv", index=False)
    p = pd.concat([b for _, b in done], ignore_index=True)
    p.to_parquet(args.out / "probabilities.parquet", index=False)
    p = p.dropna(subset=["actual"])
    p["period"] = np.select([p.goal <= "2016-12", p.goal <= "2022-07"], ["~2016", "2017-2022.07"], "2022.08~")
    rows, bins = [], []
    for (item, center, period), q in p.groupby(["item", "center", "period"]):
        up, surge, crash = q.move > 0, q.move >= q.surge_at, q.move <= q.crash_at
        b = lambda prob, y: ((prob - y) ** 2).mean()
        sure = (q.p_up >= 0.8) | (q.p_up <= 0.2)
        rows.append({"item": item, "center": center, "period": period, "n": len(q), "goals": q.goal.nunique(), "direction_hit": ((q.forecast > q.ma7) == up).mean() * 100,
                     "season_hit": ((q.base_up > 0.5) == up).mean() * 100, "up_share": up.mean() * 100, "brier_up": b(q.p_up, up), "brier_up_base": b(q.base_up, up),
                     "sure_share": sure.mean() * 100, "sure_hit": ((q.p_up > 0.5) == up)[sure].mean() * 100, "sure_season_hit": ((q.base_up > 0.5) == up)[sure].mean() * 100,
                     "surge_n": q.goal[surge].nunique(), "brier_surge": b(q.p_surge, surge), "brier_surge_base": b(q.base_surge, surge), "surge_caught": (q.p_surge >= 0.3)[surge].mean() * 100,
                     "surge_false": (q.p_surge >= 0.3)[~surge].mean() * 100, "crash_n": q.goal[crash].nunique(), "brier_crash": b(q.p_crash, crash), "brier_crash_base": b(q.base_crash, crash),
                     "crash_caught": (q.p_crash >= 0.3)[crash].mean() * 100, "crash_false": (q.p_crash >= 0.3)[~crash].mean() * 100})
        cut = pd.cut(q.p_up, np.linspace(0, 1, 6), include_lowest=True, labels=[10, 30, 50, 70, 90])
        r = q.assign(up=up).groupby(cut, observed=True).agg(n=("up", "size"), goals=("goal", "nunique"), predicted=("p_up", "mean"), happened=("up", "mean"))
        bins.append(r.assign(item=item, center=center, period=period).reset_index(names="bin"))
    s = pd.DataFrame(rows)
    s.to_csv(args.out / "direction.csv", index=False)
    pd.concat(bins).to_csv(args.out / "reliability6.csv", index=False)
    e = d[d.actual.notna() & (d.seen.fillna(0) > 0)].copy()
    for m in ("oper", "S_last", "adapt_smooth", "fixed_share", "shock2"):
        e["err_" + m] = ape(e[m], e.actual)
    big = e.groupby(["item", "goal"])[[c for c in e if c.startswith("err_")]].mean().reset_index()
    big = big[big.err_oper >= big.groupby("item").err_oper.transform(lambda v: v.quantile(0.9))].sort_values(["item", "err_oper"], ascending=[True, False])
    big.to_csv(args.out / "large_errors.csv", index=False)
    pd.set_option("display.width", 250)
    x = c[(c.level == 0.8) & (c.center == "oper")]
    print(x.pivot_table(index=["item", "method"], columns="period", values=["coverage", "interval_score", "width_pct"]).round(1).to_string())
    print(s[s.period == "2022.08~"].round(2).drop(columns=["period"]).to_string())
    print(big.groupby("item").mean(numeric_only=True).round(2))


if __name__ == "__main__":
    main()
