"""4차 판정과 지표. 기준은 RESEARCH_PLAN_R4.md 2절에 있고 점수를 보고 바꾸지 않는다.

3차 판정과 다른 점: 기준을 여럿 두고 모두 이겨야 한다. 오차가 3% 아래인 대상은 0.1%p·상대 10%를 쓴다. BH(FDR) 보정을 더한다.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r3"))
from judge3 import ape, block_ci, dm_pvalue, holm, windows  # noqa: E402

SELECT, CONFIRM, UNSEEN = (2017, 2021), (2022, 2026), (2013, 2016)
GUARD = 0.05


def bh(p: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg로 고친 q값."""
    known = sorted(((v, k) for k, v in p.items() if v == v), reverse=True)
    out, best, n = dict(p), 1.0, len(known)
    for i, (v, k) in enumerate(known):
        best = min(best, v * n / (n - i))
        out[k] = best
    return out


def metrics(pred, actual, now=None) -> dict:
    """로그 가격으로 받은 예측의 지표. now를 주면 방향 적중률도 잰다(±3%는 보합)."""
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    e, p, a = ape(pred, actual), np.exp(pred), np.exp(actual)
    out = {"n": len(e), "mape": e.mean(), "median_ape": np.median(e), "p90_ape": np.quantile(e, 0.9), "p95_ape": np.quantile(e, 0.95),
           "max_ape": e.max(), "top10_mape": np.sort(e)[-max(1, len(e) // 10):].mean(), "mae": np.abs(p - a).mean(),
           "rmse": math.sqrt(((p - a) ** 2).mean()), "wape": np.abs(p - a).sum() / a.sum() * 100, "bias_pct": ((p / a - 1) * 100).mean()}
    if now is not None:
        side = lambda m: np.where(np.abs(m) <= math.log(1.03), 0, np.sign(m))  # noqa: E731
        want, got = side(actual - np.asarray(now, float)), side(pred - np.asarray(now, float))
        out["direction3"], out["direction2"] = (want == got).mean() * 100, (np.sign(pred - now) == want)[want != 0].mean() * 100
    return out


def small(base_error: float) -> tuple[float, float]:
    """(상대 개선, %p) 문턱."""
    return (0.10, 0.1) if base_error < 3 else (0.05, 0.3)


def compare(d: pd.DataFrame, method: str, base: str, days: int, block: str = "goal") -> dict:
    """한 후보를 한 기준과 견준 값. d는 date, actual, 방법별 로그 예측을 가진다."""
    d = d.dropna(subset=["actual", base, method]).sort_values("date")
    year = d.date.dt.year
    e = pd.Series(ape(d[method], d.actual), d.index)
    b = pd.Series(ape(d[base], d.actual), d.index)
    con, sel, old = (year.between(*p) for p in (CONFIRM, SELECT, UNSEEN))
    if not con.any():
        return {}
    gain = (e - b)[con]
    yearly = gain.groupby(year[con]).mean()
    early = (e - b)[old].groupby(year[old]).mean()
    low, high = block_ci(d.loc[con, block].astype(str), gain.to_numpy())
    tail = lambda x: x[x >= x.quantile(0.9)].mean()  # noqa: E731
    relative = 1 - e[con].mean() / b[con].mean()
    need_rel, need_pp = small(b[con].mean())
    need_years = math.ceil(len(yearly) * 0.8)
    why = [w for w, bad in (
        (f"상대 개선 {need_rel:.0%} 미만", relative < need_rel), (f"{need_pp}%p 미만", b[con].mean() - e[con].mean() < need_pp),
        ("나아진 해가 모자람", (yearly < 0).sum() < need_years), ("큰 오차가 5% 넘게 나빠짐", tail(e[con]) / tail(b[con]) - 1 > GUARD),
        ("90% 구간이 0을 넘음", not high < 0), ("고르는 기간에 기준보다 나쁨", not e[sel].mean() < b[sel].mean())) if bad]
    return {"method": method, "base": base, "n": int(con.sum()), "windows": windows(d.date[con], days), "seasons": int(year[con].nunique()),
            "select_base": b[sel].mean(), "select": e[sel].mean(), "confirm_base": b[con].mean(), "confirm": e[con].mean(),
            "gain_pp": b[con].mean() - e[con].mean(), "relative_gain": relative, "better_years": int((yearly < 0).sum()), "years": len(yearly),
            "worst_year": int(e[con].groupby(year[con]).mean().idxmax()), "worst_year_mape": e[con].groupby(year[con]).mean().max(),
            "tail_change": tail(e[con]) / tail(b[con]) - 1, "ci_low": low, "ci_high": high,
            "dm_p": dm_pvalue(d.loc[con, block].astype(str), gain.to_numpy(), lag=math.ceil(days / 30)),  # 겹치는 목표 기간만큼
            "unseen_base": b[old].mean() if old.any() else np.nan, "unseen": e[old].mean() if old.any() else np.nan,
            "rechecked": bool(len(early) >= 3 and (early < 0).sum() >= math.ceil(len(early) * 0.75)), "why": "; ".join(why)}


def judge(d: pd.DataFrame, methods: list[str], bases: list[str], primary: str | None, days: int, block: str = "goal",
          min_n: int = 200) -> pd.DataFrame:
    """후보마다 기준 모두와 견준 줄. decision은 모든 기준을 함께 본 판정이다."""
    rows = []
    for m in methods:
        part = [r for b in bases if b != m and (r := compare(d, m, b, days, block))]
        if not part:
            continue
        meets = all(not r["why"] for r in part)
        enough = part[0]["n"] >= min_n and part[0]["windows"] >= (40 if days <= 30 else 15)
        if m == primary:
            decision = "REJECTED" if not meets else "INCONCLUSIVE" if not enough else \
                "HISTORICALLY_RECHECKED" if all(r["rechecked"] for r in part) else "BACKTEST_PASSED"
        else:
            decision = "EXPERIMENTAL" if meets else "REJECTED"
        rows += [{**r, "primary": m == primary, "decision": decision} for r in part]
    return pd.DataFrame(rows)


__all__ = ["ape", "bh", "block_ci", "compare", "dm_pvalue", "holm", "judge", "metrics", "windows"]
