"""R5-UNC: 80% 범위. 끝난 예측의 오차로 폭을 정하고, 최근에 벗어난 비율에 따라 폭을 고친다(적응형 conformal).

score5.py가 부른다. 정답이 나온(목표 달이 기준 달보다 앞선) 예측만 쓴다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET, STEP, MIN_MONTHS = 0.8, 0.03, 24


def intervals(g: pd.DataFrame, method: str) -> pd.DataFrame:
    """한 품목·한 거리. fixed는 지난 다섯 해 절대 오차의 80% 분위, adaptive는 분위를 기준일마다 고친다."""
    g = g.dropna(subset=[method]).sort_values(["month", "on"], ignore_index=True)
    month, goal = (pd.PeriodIndex(g[c], freq="M").astype("int64").to_numpy() for c in ("month", "goal"))
    err = np.abs(g.actual - g[method]).to_numpy()
    fixed, adaptive, level, seen = np.full(len(g), np.nan), np.full(len(g), np.nan), TARGET, set()
    for m in np.unique(month):
        now = month == m
        done = np.isfinite(err) & (goal < m)
        for i in np.flatnonzero(done & np.isfinite(adaptive)):
            if i not in seen:  # 새로 정답이 나온 예측마다 한 번: 벗어났으면 넓히고 들어왔으면 좁힌다
                seen.add(i)
                level = float(np.clip(level + STEP * (float(err[i] > adaptive[i]) - (1 - TARGET)), 0.5, 0.99))
        use = done & (month >= m - 60)
        if len(np.unique(month[use])) >= MIN_MONTHS:
            fixed[now], adaptive[now] = np.quantile(err[use], TARGET), np.quantile(err[use], level)
    return g.assign(width_fixed=fixed, width_adaptive=adaptive, error=err)


def coverage(g: pd.DataFrame, first: str, last: str) -> dict:
    q = g[g.goal.between(first, last)].dropna(subset=["width_adaptive", "error"])
    if len(q) < 12:
        return {}
    out = {"n": len(q)}
    for how in ("fixed", "adaptive"):
        w = q[f"width_{how}"]
        inside = q.error <= w
        out |= {f"coverage_{how}": inside.mean() * 100, f"worst_year_{how}": inside.groupby(q.goal.str[:4]).mean().min() * 100, f"width_pct_{how}": (np.exp(2 * w) - 1).mean() * 100,
                f"score_{how}": (2 * w + 10 * np.maximum(q.error - w, 0)).mean() * 100}
    return out
