"""6차 판정. 기준은 RESEARCH_PLAN_R6.md 2절에 있고 점수를 보고 바꾸지 않는다.

5차 judge5.compare(운영을 이기는 다섯 조건)에 단순 기준을 모두 점수로 이겨야 한다는 조건을 더한다. d에는 month('YYYY-MM'), goal('YYYY-MM'),
actual과 방법별 로그 예측이 있다. 한 목표 달을 여러 날 예측한 줄은 달로 묶어 재표본하고 검정한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / n) for n in ("r5", "r4", "r3", "r2")]
import judge5 as J5  # noqa: E402
from judge5 import CROPS, LIVESTOCK, ape, bh, holm, tail  # noqa: E402


def mape(d: pd.DataFrame, c: str) -> float:
    return float(ape(d[c], d.actual).mean())


def verdict(d: pd.DataFrame, method: str, base: str, simple: tuple[str, ...], period: dict, primary: bool, lag: int = 1) -> dict:
    """운영(base)과 단순 기준(simple)에 견준 한 줄. 단순 기준은 판정 기간의 같은 줄에서 견준다."""
    d = d.dropna(subset=["actual", method, base, *simple])
    r = J5.compare(d, method, base, period, lag=lag)
    if not r:
        return {}
    q = d[d.goal.between(*period["main"])]
    scores = {s: mape(q, s) for s in simple if s != method}
    lost = [s for s, v in scores.items() if v <= r["mape"]]
    best = min(scores, key=scores.get) if scores else None
    extra = {}
    if best:  # 가장 나은 단순 기준과의 차이도 달 단위로 재표본한다
        gain = ape(q[method], q.actual) - ape(q[best], q.actual)
        low, high = J5.block_ci(q.goal, gain)
        extra = {"best_simple": best, "best_simple_mape": scores[best], "vs_simple_ci_low": low, "vs_simple_ci_high": high,
                 "vs_simple_p": J5.dm_pvalue(q.goal, gain, lag=lag)}
    year = q.goal.str[:4]
    gain = pd.Series(ape(q[method], q.actual) - ape(q[base], q.actual), q.index)
    worst = gain.groupby(year).mean().idxmax()
    last = int(year.max())
    robust = {"without_worst_year": -gain[year != worst].mean(), "last3": -gain[year.astype(int) > last - 3].mean(), "last5": -gain[year.astype(int) > last - 5].mean()}
    decision = "REJECTED" if r["why"] else "EXPERIMENTAL" if lost or not primary else "BACKTEST_PASSED"
    if lost:
        r["why"] = "; ".join(filter(None, [r["why"], "단순 기준에 짐: " + ", ".join(lost)]))
    return {**r, **extra, **robust, "primary": primary, "decision": decision}


def judge(d: pd.DataFrame, methods: list[str], base: str, simple: tuple[str, ...], primary: tuple[str, ...], period: dict, lag: int = 1, **tags) -> pd.DataFrame:
    rows = [r for m in methods if (r := verdict(d, m, base, simple, period, m in primary, lag))]
    return pd.DataFrame(rows).assign(**tags) if rows else pd.DataFrame()


def served(d: pd.DataFrame, methods: list[str], base: str) -> pd.DataFrame:
    """없는 예측을 운영으로 되돌린 전체 서비스 표본."""
    return d.assign(**{m: d[m].fillna(d[base]) for m in methods})


def correct_many(t: pd.DataFrame) -> pd.DataFrame:
    """주 후보에는 Holm, 보조에는 BH를 붙인다."""
    key = t.apply(lambda r: "|".join(str(r[c]) for c in ("bundle", "item", "target", "method") if c in t), axis=1)
    p = pd.Series(t.dm_p.to_numpy(), key)
    main = t.primary.to_numpy(bool)
    h, q = holm(p[main].to_dict()), bh(p[~main].to_dict())
    return t.assign(holm_p=key.map(h).to_numpy(), bh_q=key.map(q).to_numpy())


__all__ = ["CROPS", "LIVESTOCK", "ape", "bh", "correct_many", "holm", "judge", "mape", "np", "served", "tail", "verdict"]
