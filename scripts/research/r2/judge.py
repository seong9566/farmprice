"""단기 예측의 채점과 채택 판정. 기준은 docs/research/round2/00_RESEARCH_PLAN.md에 있고 점수를 보고 바꾸지 않는다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SELECT, CONFIRM = (2017, 2021), (2022, 2026)
MIN_RELATIVE, MIN_YEARS, GUARD = 0.05, 4, 0.05
FLAT = 0.03
LENGTH = {"next_month": 30, "avg7": 7, "avg30": 30}


def length(target: str) -> int:
    return LENGTH.get(target) or int(target[1:])


def ape(pred, actual) -> np.ndarray:
    return np.abs(np.exp(np.asarray(pred, float) - np.asarray(actual, float)) - 1) * 100


def windows(d: pd.DataFrame, days: int) -> int:
    """겹치지 않는 목표 기간의 수."""
    n, last = 0, pd.Timestamp.min
    for day in np.sort(d.date.unique()):
        if pd.Timestamp(day) >= last:
            n, last = n + 1, pd.Timestamp(day) + pd.Timedelta(days=max(days, 1))
    return n


def month_bootstrap(d: pd.DataFrame, gain: np.ndarray, days: int, draws: int = 2000) -> tuple[float, float]:
    """이웃한 달을 예측 기간보다 길게 묶어 통째로 다시 뽑은 평균 개선의 90% 구간. 음수면 좋아진 것이다."""
    size = max(1, int(np.ceil(days / 30)))
    block = (d.date.dt.year * 12 + d.date.dt.month) // size
    g = pd.DataFrame({"b": block.to_numpy(), "g": gain}).groupby("b").g.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(len(g), size=(draws, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def judge(d: pd.DataFrame, target: str, candidates: list[str], base: str = "last") -> pd.DataFrame:
    """품목 하나, 예측 대상 하나. 고르는 기간 1등만 통과할 수 있다."""
    d = d.dropna(subset=["actual", base, *candidates]).sort_values("date")
    err = pd.DataFrame({m: ape(d[m], d.actual) for m in [base, *candidates]}, index=d.index)
    year = d.date.dt.year
    sel, con = year.between(*SELECT), year.between(*CONFIRM)
    best = err.loc[sel, candidates].mean().idxmin()
    n = windows(d[con], length(target))
    need = 40 if length(target) <= 30 else 15
    rows = []
    for m in candidates:
        e, b = err[m], err[base]
        yearly = (e - b)[con].groupby(year[con]).mean()
        tail = lambda x: x[x >= x.quantile(0.9)].mean()
        low, high = month_bootstrap(d[con], (e - b)[con].to_numpy(), length(target))
        relative = 1 - e[con].mean() / b[con].mean()
        tail_change = tail(e[con]) / tail(b[con]) - 1
        ok = (e[sel].mean() < b[sel].mean() and relative >= MIN_RELATIVE and (yearly < 0).sum() >= MIN_YEARS
              and tail_change <= GUARD and high < 0)
        challenger = m == best and e[sel].mean() < b[sel].mean()
        rows.append({"target": target, "candidate": m, "select_base": b[sel].mean(), "select": e[sel].mean(),
                     "confirm_base": b[con].mean(), "confirm": e[con].mean(), "relative_gain": relative,
                     "better_years": int((yearly < 0).sum()), "tail_change": tail_change, "gain_low": low,
                     "gain_high": high, "n": int(con.sum()), "windows": n, "challenger": challenger,
                     "decision": "PASS" if ok and challenger and n >= need else
                                 "HOLD" if ok and (challenger or m == best) else "REJECT"})
    return pd.DataFrame(rows)


def metrics(d: pd.DataFrame, method: str, base: str = "last") -> dict:
    """지침 6.3의 지표. 가격은 원/kg, 방향은 현재 가격에서 ±3%."""
    d = d.dropna(subset=["actual", method, base])
    if d.empty:
        return {"n": 0}
    p, a = np.exp(d[method].to_numpy(float)), np.exp(d.actual.to_numpy(float))
    rel = p / a - 1
    up, up_hat = d.actual - d.now, d[method] - d.now
    three = lambda x: np.where(np.abs(x) <= FLAT, 0, np.sign(x))  # noqa: E731
    moved = up_hat.abs() > 1e-9
    return {"n": len(d), "from": str(d.date.min().date()), "to": str(d.date.max().date()),
            "MAE": np.abs(p - a).mean(), "RMSE": np.sqrt(((p - a) ** 2).mean()), "MAPE": np.abs(rel).mean() * 100,
            "WAPE": np.abs(p - a).sum() / a.sum() * 100, "bias": rel.mean() * 100,
            "P90_APE": np.quantile(np.abs(rel), 0.9) * 100,
            "direction2": (np.sign(up)[moved] == np.sign(up_hat)[moved]).mean() * 100 if moved.any() else np.nan,
            "direction3": (three(up) == three(up_hat)).mean() * 100,
            "vs_base": (1 - np.abs(rel).mean() * 100 / ape(d[base], d.actual).mean()) * 100}


def record(path: Path, rows: list[dict]) -> None:
    """실험마다 한 줄. 같은 번호는 새 결과로 바꾼다."""
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    ids = {r["experiment_id"] for r in rows}
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                            for r in [*(o for o in old if o["experiment_id"] not in ids), *rows]), encoding="utf-8")
