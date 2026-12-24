"""3차 채점과 판정. 기준은 RESEARCH_PLAN_R3.md 3.2·3.3에 있고 점수를 보고 바꾸지 않는다.

2차 판정(r2/judge.py)과 다른 점: 통과할 수 있는 후보를 점수가 아니라 계획에서 미리 정한다(primary).
MAPE 0.3%p 조건과 Diebold-Mariano p값을 더한다. 기준(base)은 호출하는 쪽이 정한다.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SELECT, CONFIRM = (2017, 2021), (2022, 2026)
MIN_RELATIVE, MIN_PP, GUARD, MIN_N = 0.05, 0.3, 0.05, 200


def ape(pred, actual) -> np.ndarray:
    """로그 가격 두 개의 절대 백분율 오차."""
    return np.abs(np.exp(np.asarray(pred, float) - np.asarray(actual, float)) - 1) * 100


def windows(dates, days: int) -> int:
    """겹치지 않는 목표 기간의 수."""
    n, last = 0, pd.Timestamp.min
    for day in np.sort(pd.DatetimeIndex(dates).unique()):
        if day >= last:
            n, last = n + 1, day + pd.Timedelta(days=max(days, 1))
    return n


def block_ci(block, gain: np.ndarray, draws: int = 2000, level: float = 0.90) -> tuple[float, float]:
    """block(목표 달 따위)을 통째로 다시 뽑은 평균의 구간. 씨앗 0."""
    g = pd.DataFrame({"b": np.asarray(block), "g": gain}).groupby("b").g.agg(["sum", "size"]).to_numpy()
    if len(g) < 2:
        return float("nan"), float("nan")
    pick = np.random.default_rng(0).integers(len(g), size=(draws, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, (1 + level) / 2))


def dm_pvalue(block, gain: np.ndarray, lag: int = 0) -> float:
    """block 평균의 손실 차이가 0인지 보는 Diebold-Mariano 검정(양쪽). 이웃 block의 겹침은 lag만큼 Newey-West로 감안한다."""
    x = pd.Series(gain).groupby(np.asarray(block)).mean().sort_index().to_numpy()
    n = len(x)
    if n < 8:
        return float("nan")
    u = x - x.mean()
    var = (u @ u) / n
    for k in range(1, min(lag, n - 2) + 1):
        var += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    if var <= 0:
        return float("nan")
    z = x.mean() / math.sqrt(var / n)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm 방식으로 고친 p값. 빈 값은 그대로 둔다."""
    known = sorted((v, k) for k, v in p.items() if v == v)
    out, worst = dict(p), 0.0
    for i, (v, k) in enumerate(known):
        worst = max(worst, min(1.0, (len(known) - i) * v))
        out[k] = worst
    return out


def evaluate(d: pd.DataFrame, days: int, methods: list[str], base: str, primary: str | None,
             select: tuple[int, int] | None = SELECT, confirm: tuple[int, int] = CONFIRM, block: str = "goal",
             floor: str | None = None) -> pd.DataFrame:
    """예측 표(date, actual, 방법별 로그 예측, block 열)를 채점한다. 한 품목·한 예측 대상.

    primary만 BACKTEST_PASSED가 될 수 있다. 기준을 채운 보조는 EXPERIMENTAL로 남고 나머지는 REJECTED다.
    floor(더 단순한 방법)를 주면 확인 기간에 floor보다 나쁜 후보는 통과하지 못한다.
    """
    d = d.dropna(subset=["actual", base, *methods]).sort_values("date")
    if d.empty:
        return pd.DataFrame()
    err = pd.DataFrame({m: ape(d[m], d.actual) for m in dict.fromkeys([base, *methods, *([floor] if floor else [])])}, index=d.index)
    year = d.date.dt.year
    con = year.between(*confirm)
    sel = year.between(*select) if select else pd.Series(False, d.index)
    n_win, need = windows(d.date[con], days), 40 if days <= 30 else 15
    tail = lambda x: x[x >= x.quantile(0.9)].mean()  # noqa: E731
    years = sorted(year[con].unique())
    rows = []
    for m in methods:
        e, b = err[m], err[base]
        gain = (e - b)[con]
        yearly = gain.groupby(year[con]).mean()
        low, high = block_ci(d.loc[con, block].astype(str), gain.to_numpy())
        pp, relative = b[con].mean() - e[con].mean(), 1 - e[con].mean() / b[con].mean() if b[con].mean() else np.nan
        tail_change = tail(e[con]) / tail(b[con]) - 1 if con.any() and tail(b[con]) else np.nan
        need_years = math.ceil(len(years) * 0.8) if len(years) >= 5 else len(years)
        meets = bool(relative >= MIN_RELATIVE and pp >= MIN_PP and (yearly < 0).sum() >= need_years and tail_change <= GUARD and high < 0
                     and (not select or e[sel].mean() < b[sel].mean()))
        simpler_wins = bool(floor and err[floor][con].mean() < e[con].mean())
        enough = int(con.sum()) >= MIN_N and n_win >= need
        if m == primary:
            decision = "REJECTED" if not meets or simpler_wins else "BACKTEST_PASSED" if enough else "INCONCLUSIVE"
        else:
            decision = "EXPERIMENTAL" if meets and not simpler_wins else "REJECTED"
        why = [w for w, bad in (("상대 개선 5% 미만", not relative >= MIN_RELATIVE), ("0.3%p 미만", not pp >= MIN_PP),
                                ("나아진 해가 모자람", (yearly < 0).sum() < need_years), ("큰 오차가 5% 넘게 나빠짐", not tail_change <= GUARD),
                                ("90% 구간이 0을 넘음", not high < 0), ("고르는 기간에 기준보다 나쁨", bool(select) and not e[sel].mean() < b[sel].mean()),
                                ("더 단순한 방법이 나음", simpler_wins), ("표본이나 독립 구간이 모자람", meets and not enough)) if bad]
        rows.append({"method": m, "base": base, "primary": m == primary, "n": int(con.sum()), "windows": n_win, "need_windows": need,
                     "select_base": b[sel].mean() if select else np.nan, "select": e[sel].mean() if select else np.nan,
                     "confirm_base": b[con].mean(), "confirm": e[con].mean(), "gain_pp": pp, "relative_gain": relative,
                     "better_years": int((yearly < 0).sum()), "years": len(years), "tail_change": tail_change, "ci_low": low, "ci_high": high,
                     "dm_p": dm_pvalue(d.loc[con, block].astype(str), gain.to_numpy(), lag=max(0, math.ceil(days / 30) - 1)),
                     "floor_mape": err[floor][con].mean() if floor else np.nan, "meets": meets, "decision": decision, "why": "; ".join(why)})
    return pd.DataFrame(rows)


def confirmed_elsewhere(d: pd.DataFrame, method: str, base: str, period: tuple[int, int]) -> dict:
    """다른 기간에서도 기준보다 나은지(해의 3/4 이상). INDEPENDENTLY_CONFIRMED의 조건."""
    d = d.dropna(subset=["actual", base, method])
    d = d[d.date.dt.year.between(*period)]
    if d.empty:
        return {"period": period, "n": 0, "confirmed": False}
    gain = pd.Series(ape(d[method], d.actual) - ape(d[base], d.actual), index=d.index)
    yearly = gain.groupby(d.date.dt.year).mean()
    return {"period": list(period), "n": len(d), "base": float(ape(d[base], d.actual).mean()), "cand": float(ape(d[method], d.actual).mean()),
            "better_years": int((yearly < 0).sum()), "years": len(yearly),
            "confirmed": bool(gain.mean() < 0 and (yearly < 0).sum() >= math.ceil(len(yearly) * 0.75))}
