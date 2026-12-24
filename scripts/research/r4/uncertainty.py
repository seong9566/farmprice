"""예측 범위(p10·p50·p90)와 방향 확률: 앞선 다섯 해의 같은 품목·대상 오차 분포로 만든다. 계획 덧붙임 1.

    python scripts/research/r4/uncertainty.py --out data/processed/research-r4   # short.py, now.py 다음, 약 30초
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import daily as D  # noqa: E402
import judge4 as J  # noqa: E402
import monthly_mix  # noqa: E402, F401  (달 목표의 끝을 D.target_end에 더한다)

FLAT = np.log(1.03)
YEARS, MIN_ROWS = 5, 150
QUANTILES = (0.1, 0.5, 0.9)


def past_errors(g: pd.DataFrame, method: str, before: pd.Timestamp, target: str) -> pd.DataFrame:
    """before 전에 정답이 모두 나온 앞선 다섯 해의 (오차, 변동성)."""
    end = D.target_end(pd.DatetimeIndex(g.date), target)
    use = (end < before) & (g.date >= before - pd.DateOffset(years=YEARS)) & g.actual.notna() & g[method].notna()
    return pd.DataFrame({"error": (g.actual - g[method])[use], "vol": g.vol30[use], "bucket": g.bucket[use]})


def spread(errors: np.ndarray, point: np.ndarray, now: np.ndarray, scale=1.0) -> pd.DataFrame:
    """오차 표본으로 분위와 방향 확률. scale은 vol 방법에서 쓰는 지금의 변동성."""
    scale = np.broadcast_to(scale, point.shape)
    q = np.quantile(errors, QUANTILES)
    ordered = np.sort(errors)
    under = lambda limit: np.searchsorted(ordered, (now + limit - point) / scale) / len(ordered)  # noqa: E731
    down, below = under(-FLAT), under(FLAT)
    out = pd.DataFrame({f"p{int(k * 100)}": point + v * scale for k, v in zip(QUANTILES, q)})
    return out.assign(probability_up=1 - below, probability_flat=below - down, probability_down=down,
                      risk_probability=np.mean(np.abs(np.expm1(-ordered)) > 0.10) if np.all(scale == 1) else np.nan)


def walk(g: pd.DataFrame, method: str, target: str) -> pd.DataFrame:
    out = []
    for year in range(2017, g.date.dt.year.max() + 1):
        past = past_errors(g, method, pd.Timestamp(year, 1, 1), target)
        now = g[(g.date.dt.year == year) & g[method].notna()]
        for b, part in now.groupby("bucket"):
            e = past[past.bucket == b]
            if len(e) < MIN_ROWS / (3 if target == "current_month" else 1):
                continue
            for how in ("empirical", "vol"):
                floor = e.vol.quantile(0.1)
                scale = 1.0 if how == "empirical" else np.maximum(part.vol30.fillna(e.vol.median()), floor).to_numpy()
                errors = e.error.to_numpy() if how == "empirical" else (e.error / np.maximum(e.vol.fillna(e.vol.median()), floor)).to_numpy()
                s = spread(errors, part[method].to_numpy(), part.now.to_numpy(), scale)
                out.append(pd.concat([part[["item", "date", "goal", "refresh", "now", "actual"]].reset_index(drop=True), s], axis=1
                                     ).assign(target=target, method=method, interval=how, point=part[method].to_numpy(), bucket=b))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def season_rates(g: pd.DataFrame, target: str) -> pd.DataFrame:
    """앞선 해들의 같은 때(앞뒤 10일) 같은 기간 움직임의 오름·보합·내림 빈도(라플라스 +1). 계절만 아는 기준 확률."""
    move, end = (g.actual - g.now).to_numpy(), D.target_end(pd.DatetimeIndex(g.date), target).to_numpy()
    known = np.isfinite(move)
    side = np.where(np.abs(move) <= FLAT, 1, np.where(move > 0, 0, 2))[known]  # 0 오름, 1 보합, 2 내림
    doy, year, end = g.date.dt.dayofyear.to_numpy(), g.date.dt.year.to_numpy(), end[known]
    old_doy, old_year, rows = doy[known], year[known], []
    first, span = year.min(), int(year.max() - year.min() + 1)
    for d, y, when in zip(doy, year, g.date.to_numpy()):
        gap = np.abs(old_doy - d)
        use = (old_year < y) & (np.minimum(gap, 365 - gap) <= 10) & (end < when)
        count = np.bincount((old_year[use] - first) * 3 + side[use], minlength=3 * span).reshape(span, 3)
        votes = count.argmax(axis=1)[count.any(axis=1)]  # 한 해가 한 표
        rows.append(np.bincount(votes, minlength=3) + 1)
    r = np.array(rows, float)
    return pd.DataFrame(r / r.sum(axis=1, keepdims=True), columns=["season_up", "season_flat", "season_down"], index=g.index)


def one(g: pd.DataFrame) -> pd.DataFrame:
    """품목·대상 하나의 모든 방법."""
    g, target = g.sort_values("date").reset_index(drop=True), g.target.iloc[0]
    season = season_rates(g, target).assign(date=g.date)
    made = [walk(g, m, target) for m in ("now_ridge", "stack", "oper") if g[m].notna().any()]
    return pd.concat([w.merge(season, on="date") for w in made if len(w)], ignore_index=True)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (item, target, method, how), g in d.dropna(subset=["actual"]).groupby(["item", "target", "method", "interval"], sort=False):
        for period, span in (("2017~2021", J.SELECT), ("2022~2026", J.CONFIRM)):
            q = g[g.date.dt.year.between(*span)]
            if len(q) < 30:
                continue
            low, high = q.p10, q.p90
            miss = 2 / 0.2 * (np.maximum(low - q.actual, 0) + np.maximum(q.actual - high, 0))
            want = np.where((q.actual - q.now).abs() <= FLAT, 0, np.sign(q.actual - q.now))
            p, s = q[["probability_up", "probability_flat", "probability_down"]].to_numpy(), q[["season_up", "season_flat", "season_down"]].to_numpy()
            hot = np.column_stack([want == 1, want == 0, want == -1]).astype(float)
            brier, ref = ((p - hot) ** 2).sum(axis=1), ((s - hot) ** 2).sum(axis=1)
            lo, hi = J.block_ci(q.goal.astype(str), ref - brier)
            pick, rule = np.array([1, 0, -1])[p.argmax(axis=1)], np.array([1, 0, -1])[s.argmax(axis=1)]
            differ = pick != rule
            quant = {f"pinball{int(k * 100)}": np.maximum(k * (q.actual - q[f"p{int(k * 100)}"]), (k - 1) * (q.actual - q[f"p{int(k * 100)}"])).mean() * 100
                     for k in QUANTILES}
            big = (q.actual - q.now).abs() > np.log(1.10)
            rows.append({"item": item, "target": target, "method": method, "interval": how, "period": period, "n": len(q),
                         "coverage80": q.actual.between(low, high).mean() * 100, "worst_year_coverage": q.actual.between(low, high).groupby(q.date.dt.year).mean().min() * 100,
                         "coverage_when_moved_10pct": q.actual.between(low, high)[big].mean() * 100 if big.sum() >= 10 else np.nan,
                         "width_pct": (np.exp(high - low) - 1).mean() * 100, "interval_score": ((high - low) + miss).mean() * 100, **quant,
                         "hit": (pick == want).mean() * 100, "season_hit": (rule == want).mean() * 100, "differs": differ.mean() * 100,
                         "hit_when_differs": (pick == want)[differ].mean() * 100 if differ.sum() >= 10 else np.nan,
                         "season_hit_when_differs": (rule == want)[differ].mean() * 100 if differ.sum() >= 10 else np.nan,
                         "brier": brier.mean(), "brier_season": ref.mean(), "bss": 1 - brier.mean() / ref.mean(), "brier_gain_low": lo, "brier_gain_high": hi})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    s, n = pd.read_parquet(out / "short.parquet"), pd.read_parquet(out / "now.parquet")
    vol = {}
    for item, g in s[s.target == "d7"].groupby("item"):
        p = g.set_index("date").now.sort_index()
        vol[item] = p.diff().rolling("30D", min_periods=8).std()
    s["bucket"] = 0
    n = n.assign(target="current_month", bucket=np.minimum((n.ratio * 3).astype(int), 2))
    keep = ["item", "target", "date", "goal", "refresh", "now", "actual", "bucket"]
    d = pd.concat([s[[*keep, "stack", "oper"]], n[[*keep, "now_ridge", "oper"]]], ignore_index=True)
    d["vol30"] = [vol[i].get(t, np.nan) for i, t in zip(d["item"], d.date)]
    with ProcessPoolExecutor(4) as pool:
        p = pd.concat(pool.map(one, [g for _, g in d.groupby(["item", "target"], sort=False)]), ignore_index=True)
    p.to_parquet(out / "uncertainty.parquet", index=False)
    t = summary(p)
    t.round(4).to_csv(out / "uncertainty.csv", index=False)
    pd.set_option("display.width", 260, "display.max_rows", 300, "display.max_columns", 40)
    print(t[(t.period == "2022~2026")].drop(columns=["pinball10", "pinball50", "pinball90", "period"]).round(2).to_string())


if __name__ == "__main__":
    main()
