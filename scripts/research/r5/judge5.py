"""5차 판정. 기준은 RESEARCH_PLAN_R5.md 2절에 있고 점수를 보고 바꾸지 않는다. 지표와 검정은 4차 judge4.py를 쓴다."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r4"))
from judge4 import ape, bh, block_ci, dm_pvalue, holm, metrics, small  # noqa: E402

GUARD = 0.05
CROPS = {"main": ("2022-01", "2026-12"), "other": ("2017-01", "2021-12")}
LIVESTOCK = {"main": ("1900-01", "2022-07"), "other": ("2025-06", "2026-11")}


def tail(e: np.ndarray) -> float:
    return float(np.sort(e)[-max(1, len(e) // 10):].mean())


def compare(d: pd.DataFrame, method: str, base: str, period: dict, by: str = "goal", lag: int = 1) -> dict:
    """d는 goal('YYYY-MM' 문자열)과 로그 예측, actual을 가진다. 두 방법이 모두 있는 줄만 같은 표본으로 견준다."""
    d = d.dropna(subset=["actual", method, base]).sort_values(["goal", "month"])
    e, b = pd.Series(ape(d[method], d.actual), d.index), pd.Series(ape(d[base], d.actual), d.index)
    main, other = (d[by].between(*period[p]) for p in ("main", "other"))
    if main.sum() < 8:
        return {}
    gain, year = (e - b)[main], d[by][main].str[:4]
    yearly = gain.groupby(year).mean()
    low, high = block_ci(d.goal[main], gain.to_numpy())
    em, bm = e[main].mean(), b[main].mean()
    need_rel, need_pp = small(bm)
    need_years = math.ceil(len(yearly) * (0.7 if len(yearly) >= 8 else 0.8))
    change = tail(e[main].to_numpy()) / tail(b[main].to_numpy()) - 1
    best = yearly.idxmin()
    keep = year != best
    has_other = other.any()
    why = [w for w, bad in ((f"상대 개선 {need_rel:.0%} 미만", 1 - em / bm < need_rel), (f"{need_pp}%p 미만", bm - em < need_pp),
                            ("나아진 해가 모자람", (yearly < 0).sum() < need_years), ("큰 오차가 5% 넘게 나빠짐", change > GUARD),
                            ("90% 구간이 0을 넘음", not high < 0), ("다른 기간에서 나빠짐", has_other and e[other].mean() > b[other].mean()),
                            ("다른 기간을 잴 수 없음", not has_other)) if bad]
    return {"method": method, "base": base, "n": int(main.sum()), "goals": int(d.goal[main].nunique()), "first": d.goal[main].min(), "last_goal": d.goal[main].max(),
            "base_mape": bm, "mape": em, "gain_pp": bm - em, "relative_gain": 1 - em / bm, "better_years": int((yearly < 0).sum()), "years": len(yearly),
            "tail_change": change, "ci_low": low, "ci_high": high, "dm_p": dm_pvalue(d.goal[main], gain.to_numpy(), lag=lag),
            "other_n": int(other.sum()), "other_base": b[other].mean() if has_other else np.nan, "other": e[other].mean() if has_other else np.nan,
            "without_best_year": -gain[keep].mean() if keep.any() else np.nan, "why": "; ".join(why)}


def judge(d: pd.DataFrame, methods: list[str], bases: list[str], primary: str | tuple, period: dict, lag: int = 1, cap: str = "BACKTEST_PASSED") -> pd.DataFrame:
    primary = (primary,) if isinstance(primary, str) else tuple(primary or ())
    rows = []
    for m in methods:
        part = [r for b in bases if b != m and (r := compare(d, m, b, period, lag=lag))]
        if part:
            meets = all(not r["why"] for r in part)
            decision = "REJECTED" if not meets else cap if m in primary else "EXPERIMENTAL"
            rows += [{**r, "primary": m in primary, "decision": decision} for r in part]
    return pd.DataFrame(rows)


__all__ = ["CROPS", "LIVESTOCK", "ape", "bh", "compare", "holm", "judge", "metrics", "tail"]
