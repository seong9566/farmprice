"""H1·H2: 전문가(릿지, 나무, 기반 모델)와 통합 결합 r7_stack을 걷는 창으로 만든다.

    python scripts/research/r7/model7.py --out out/r7        # 약 10분. day7_pred.parquet, mon7_pred.parquet, stack_weights.csv

배우는 값은 모두 정답이 나온(known < 다시 배우는 달의 1일) 줄에서만 온다. 릿지와 결합 무게는 달마다, 나무 모델은 해마다 다시 배운다.
결합은 0 이상·합 1 무게를 같은 무게 쪽으로 절반 당긴다(4차 stack의 식). 값은 로그 가격이다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import data7 as X
from frame7 import LIVE_FEATURES

FM = ("chronos2", "timesfm25", "toto2")
FIRST_PRED, FIRST_STACK = "2013-01", "2017-01"
MIN_ROWS, MIN_GOALS = 300, 24
TREES = {"objective": "l1", "num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 100, "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1,
         "verbose": -1, "seed": 0, "num_threads": 1}
ROUNDS = 200
DAY_EXPERTS = ["now", "ma7", "season_half", "ridge", "lgbm", "fm"]
MON_FEATURES = ["f_last", "f_ma7", "f_mtd", "f_last_s", "f_mtd_s", "chg7", "chg30", "f_ma30", "f_move", "f_now"]


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float = 0.1):
    """빈 값은 평균으로 채우고 표준화한 릿지(2차 short_term.ridge_fit과 같은 식)."""
    mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = np.clip(np.nan_to_num((x - mean) / sd), -4, 4)
    base = y.mean()
    beta = np.linalg.solve(z.T @ z + penalty * len(y) * np.eye(z.shape[1]), z.T @ (y - base))
    return lambda new: base + np.clip(np.nan_to_num((new - mean) / sd), -4, 4) @ beta


def months(when: pd.Series, first: str) -> list[pd.Period]:
    return list(pd.period_range(max(pd.Period(first, "M"), when.min().to_period("M")), when.max().to_period("M"), freq="M"))


def walk_ridge(when: pd.Series, known: pd.Series, x: np.ndarray, y: np.ndarray, usable: np.ndarray, first: str = FIRST_PRED, least: int = 200) -> np.ndarray:
    out, period = np.full(len(y), np.nan), when.dt.to_period("M")
    for m in months(when, first):
        train, test = usable & np.isfinite(y) & (known < m.to_timestamp()).to_numpy(), usable & (period == m).to_numpy()
        if train.sum() >= least and test.any():
            out[test] = ridge_fit(x[train], y[train])(x[test])
    return out


def walk_trees(when: pd.Series, known: pd.Series, x: pd.DataFrame, y: np.ndarray, scale_by: np.ndarray, usable: np.ndarray, first: str = FIRST_PRED) -> np.ndarray:
    """해마다 1월 1일에 다시 배운다. 묶음(scale_by)마다 움직임의 크기가 달라 표준편차로 나눠 함께 배운다."""
    import lightgbm as lgb

    out, year = np.full(len(y), np.nan), when.dt.year.to_numpy()
    for yr in range(int(first[:4]), int(year.max()) + 1):
        train, test = usable & np.isfinite(y) & (known < pd.Timestamp(yr, 1, 1)).to_numpy(), usable & (year == yr)
        if train.sum() < 500 or not test.any():
            continue
        size = {g: max(y[train & (scale_by == g)].std(), 1e-6) for g in np.unique(scale_by[train])}
        s = np.array([size.get(g, np.nan) for g in scale_by])
        ok = test & np.isfinite(s)
        model = lgb.train(TREES, lgb.Dataset(x[train], y[train] / s[train], categorical_feature=["code"]), ROUNDS)
        out[ok] = model.predict(x[ok]) * s[ok]
    return out


def stack(g: pd.DataFrame, names: list[str], anchor: str, when: str, least_goals: int = 0) -> tuple[np.ndarray, list[dict]]:
    """앞선 표본 밖 예측으로 배운 0 이상·합 1 무게를 같은 무게 쪽으로 절반 당긴다. 이력이 모자라면 같은 무게."""
    pred, y, a = g[names].to_numpy(float), g.actual.to_numpy(float), g[anchor].to_numpy(float)
    full, period, known = np.isfinite(pred).all(axis=1), g[when].dt.to_period("M"), g.known
    equal, out, log = np.full(len(names), 1 / len(names)), np.full(len(g), np.nan), []
    goals = g.goal.to_numpy() if "goal" in g else None
    for m in months(g[when], FIRST_STACK):
        test = full & (period == m).to_numpy()
        if not test.any():
            continue
        train = full & np.isfinite(y) & (known < m.to_timestamp()).to_numpy()
        w = equal
        if train.sum() >= MIN_ROWS and (goals is None or len(np.unique(goals[train])) >= least_goals):
            big = 1e3  # 합이 1이라는 조건
            w, _ = nnls(np.vstack([pred[train] - a[train, None], np.full(len(names), big)]), np.append(y[train] - a[train], big))
            w = 0.5 * w / w.sum() + 0.5 * equal
        out[test] = pred[test] @ w
        log.append({"month": str(m), "rows": int(train.sum()), **dict(zip(names, np.round(w, 3)))})
    return out, log


# ---------- 기반 모델 경로를 대상별 값으로 ----------

def fm_paths(out: Path) -> pd.DataFrame | None:
    """받은 모델들의 로그 변화 경로를 평균한다. (품목, 날짜) → c1..c64."""
    parts = [pd.read_parquet(f).set_index(["item", "date"]) for m in FM if (f := out / f"fm_{m}.parquet").exists()]
    if not parts:
        return None
    mean = sum(p.to_numpy(float) for p in parts) / len(parts)
    return pd.DataFrame(mean, index=parts[0].index, columns=parts[0].columns)


def steps_to(day: np.ndarray, target: np.ndarray) -> np.ndarray:
    """기준 거래일에서 목표 날짜까지의 영업일 수(목표가 쉬는 날이면 다음 영업일)."""
    return np.busday_count(day.astype("datetime64[D]"), np.busday_offset(target.astype("datetime64[D]"), 0, roll="forward"))


def fm_day(paths: pd.DataFrame, item: str, date: pd.Series, target: str) -> np.ndarray:
    c = paths.to_numpy()
    at = paths.index.get_indexer(pd.MultiIndex.from_arrays([[item] * len(date), date.dt.strftime("%Y-%m-%d")]))
    day, span = date.to_numpy(), int(target.lstrip("davg"))
    n = np.clip(steps_to(day, day + np.timedelta64(span, "D")), 1, c.shape[1])
    out = np.full(len(date), np.nan)
    ok = at >= 0
    if target.startswith("d"):
        out[ok] = c[at[ok], n[ok] - 1]
    else:
        out[ok] = [np.log(np.exp(c[i, :k]).mean()) for i, k in zip(at[ok], n[ok])]
    return out


def fm_month(paths: pd.DataFrame, item: str, date: pd.Series, goal: pd.Series) -> np.ndarray:
    """마지막 거래일에서 본 목표 달 평균의 로그 변화. 경로가 목표 달의 영업일을 열 개 이상 덮을 때만."""
    c = paths.to_numpy()
    out = np.full(len(date), np.nan)
    ok = date.notna().to_numpy()
    at = np.full(len(date), -1)
    at[ok] = paths.index.get_indexer(pd.MultiIndex.from_arrays([[item] * int(ok.sum()), date[ok].dt.strftime("%Y-%m-%d")]))
    g = pd.PeriodIndex(goal, freq="M")
    first = g.to_timestamp().to_numpy().astype("datetime64[D]")
    last = (g + 1).to_timestamp().to_numpy().astype("datetime64[D]")
    for i in np.flatnonzero(at >= 0):
        d = date.iloc[i].to_numpy().astype("datetime64[D]") if hasattr(date.iloc[i], "to_numpy") else np.datetime64(date.iloc[i], "D")
        a, b = int(np.busday_count(d, first[i])), int(np.busday_count(d, last[i]))
        a, b = max(a, 1), min(b, c.shape[1] + 1)  # 영업일 a..b-1번째가 목표 달이다
        if b - a >= 10:
            out[i] = np.log(np.exp(c[at[i], a - 1:b - 1]).mean())
    return out


# ---------- 일 단위 대상 ----------

def day_cell(job: tuple) -> pd.DataFrame:
    """한 품목 × 대상의 결합. 전문가가 모두 있는 줄만 결합하고, 기반 모델을 뺀 결합도 함께 낸다."""
    g, names = job
    g = g.sort_values("date").reset_index(drop=True)
    g["r7_stack"], log = stack(g, names, "now", "date")
    g["r7_stack_nofm"], _ = stack(g, [n for n in names if n != "fm"], "now", "date")
    g.attrs["log"] = [{"item": g["item"].iloc[0], "target": g.target.iloc[0], **r} for r in log]
    return g


def day_models(out: Path) -> tuple[pd.DataFrame, list[dict]]:
    d = pd.read_parquet(out / "day7.parquet")
    paths, parts = fm_paths(out), []
    live = d[d["item"].isin(X.LIVE)].sort_values(["target", "item", "date"]).reset_index(drop=True)
    span = live.target.str.lstrip("davg").astype(int)
    goal_day = live.date + pd.to_timedelta(np.where(live.target.str.startswith("d"), span, 0), unit="D")
    dow = np.column_stack([(live.date.dt.dayofweek == k) for k in range(5)] + [(goal_day.dt.dayofweek.clip(upper=4) == k) & live.target.str.startswith("d") for k in range(5)]).astype(float)
    for target, g in live.groupby("target", sort=False):
        y, rows = (g.actual - g.now).to_numpy(), g.index.to_numpy()
        x = np.column_stack([g[LIVE_FEATURES].to_numpy(float), dow[rows]])
        g = g.assign(ridge=np.nan, lgbm=np.nan)
        for item in X.LIVE:
            at = (g["item"] == item).to_numpy()
            g.loc[at, "ridge"] = g.now[at] + walk_ridge(g.date[at], g.known[at], x[at], y[at], np.ones(at.sum(), bool))
        code = (g["item"] == "beef").astype(int).to_numpy()
        table = pd.DataFrame(x, columns=[*LIVE_FEATURES, *(f"dow{k}" for k in range(5)), *(f"to{k}" for k in range(5))]).assign(code=code)
        g["lgbm"] = g.now + walk_trees(g.date, g.known, table, y, code, np.ones(len(g), bool))
        parts.append(g)
    d = pd.concat([d[d["item"].isin(X.CROPS)], *parts], ignore_index=True)
    d["fm"] = np.nan
    if paths is not None:
        for (item, target), g in d.groupby(["item", "target"]):
            d.loc[g.index, "fm"] = g.now + fm_day(paths, item, g.date, target)
    names = DAY_EXPERTS if paths is not None else [n for n in DAY_EXPERTS if n != "fm"]
    with ProcessPoolExecutor(4) as pool:
        cells = list(pool.map(day_cell, [(g, names) for _, g in d.groupby(["item", "target"], sort=False)]))
    return pd.concat(cells, ignore_index=True), [r for c in cells for r in c.attrs["log"]]


# ---------- 월 대상 ----------

def mon_features(t: pd.DataFrame) -> pd.DataFrame:
    live = t["item"].isin(X.LIVE)
    mtd = t.mtd_w.where(live, t.mtd)
    t = t.assign(f_last=t["last"] - t.base_now, f_ma7=t.ma7 - t.base_now, f_mtd=mtd - t.base_now, f_ma30=t["last"] - t.ma30, f_move=t.base - t.base_now, f_now=t.base_now - t.month_last)
    t["f_last_s"], t["f_mtd_s"] = t.f_last * t.s, t.f_mtd * t.s
    t["S_last"] = t.base + 0.5 * t.f_last
    t["mtd_05"] = t.base + 0.5 * t.f_mtd
    return t


def mon_cell(job: tuple) -> pd.DataFrame:
    """한 품목 × k. 견줄 수 없는 줄(당월 거래 없음, 품종이 바뀌는 달)은 모든 전문가가 운영 값이다."""
    g, paths = job
    g = g.sort_values(["origin", "k"]).reset_index(drop=True)
    item, k, ok = g["item"].iloc[0], int(g.k.iloc[0]), g.comparable.to_numpy(bool)
    y = (g.actual - g.base).to_numpy()
    g["ridge_e"] = g.base + walk_ridge(g.origin, g.known, g[MON_FEATURES].to_numpy(float), y, ok, least=MIN_ROWS)
    g["fm"] = (g["last"] + fm_month(paths, item, g.date, g.goal)) if (paths is not None and k == 1) else np.nan
    names = ["base", "S_last", "mtd_05", "ridge_e", "season_half"]
    if item in X.LIVE or k <= 3:
        names.append("lgbm_e")
    if k == 1 and paths is not None:
        names.append("fm")
    q = g[ok]
    s, log = stack(q, names, "base", "origin", MIN_GOALS)
    g["r7_stack"], g["r7_stack_nofm"] = g.base, g.base
    g.loc[ok, "r7_stack"] = np.where(np.isfinite(s), s, np.nan)
    s2, _ = stack(q, [n for n in names if n != "fm"], "base", "origin", MIN_GOALS)
    g.loc[ok, "r7_stack_nofm"] = np.where(np.isfinite(s2), s2, np.nan)
    # 결합을 만들 수 없는 줄(초기, 기반 모델 없음)은 기반 모델을 뺀 결합, 그것도 없으면 마지막 가격 절반 보정으로 내린다
    g["r7_served"] = g.r7_stack.fillna(g.r7_stack_nofm).fillna(g.S_last).fillna(g.base)
    g.attrs["log"] = [{"item": item, "target": f"k{k}", **r} for r in log]
    return g


def mon_models(out: Path) -> tuple[pd.DataFrame, list[dict]]:
    t = pd.read_parquet(out / "mon7.parquet")
    t["date"] = pd.to_datetime(t.date)
    bulb, t = t[t["item"] == "bulb"].assign(r7_stack=lambda b: b.base, r7_stack_nofm=lambda b: b.base, r7_served=lambda b: b.base), mon_features(t[t["item"] != "bulb"].reset_index(drop=True))
    for c in ("r4_stack", "r4_ridge", "r4_lgbm", "r4_e"):  # 품종이 바뀌는 달의 4차 값은 다른 품종의 가격이다
        t.loc[~t.comparable, c] = np.nan
    t["lgbm_e"] = t.r4_lgbm
    live = t[t["item"].isin(X.LIVE)]
    for k, g in live.groupby("k"):
        ok, y = g.comparable.to_numpy(bool), (g.actual - g.base).to_numpy()
        code = (g["item"] == "beef").astype(int).to_numpy()
        table = g[MON_FEATURES].assign(s=g.s, goal_month=pd.PeriodIndex(g.goal, freq="M").month, code=code).reset_index(drop=True)
        t.loc[g.index, "lgbm_e"] = g.base.to_numpy() + walk_trees(g.origin.reset_index(drop=True), g.known.reset_index(drop=True), table, y, code, ok)
    paths = fm_paths(out)
    with ProcessPoolExecutor(4) as pool:
        cells = list(pool.map(mon_cell, [(g, paths) for _, g in t.groupby(["item", "k"], sort=False)]))
    return pd.concat([*cells, bulb], ignore_index=True), [r for c in cells for r in c.attrs["log"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=["day", "mon"])
    args = parser.parse_args()
    logs = []
    if args.only != "mon":
        d, log = day_models(args.out)
        d.to_parquet(args.out / "day7_pred.parquet", index=False)
        logs += log
    if args.only != "day":
        m, log = mon_models(args.out)
        m.to_parquet(args.out / "mon7_pred.parquet", index=False)
        logs += log
    pd.DataFrame(logs).to_csv(args.out / ("stack_weights.csv" if not args.only else f"stack_weights_{args.only}.csv"), index=False)


if __name__ == "__main__":
    main()
