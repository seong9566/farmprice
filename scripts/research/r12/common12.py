"""12차 공통: 경로, 블록 부트스트랩 판정, Holm 보정, 기준일(23일 오전 9시 = 22일까지의 거래) 고르기.

모든 예측과 정답은 로그 가격이다. 오차는 |exp(예측-정답)-1| × 100(%).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(os.environ.get("FARMPRICE_W", "/home/user/w"))
RAW = Path(os.environ.get("FARMPRICE_RAW", "/home/user/d/raw"))
OUT = W / "r12"
HERE = Path(__file__).parent
DEV, HEAD = ("2016-01", "2021-12"), ("2022-01", "2026-11")
KO = {"onion": "양파", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지", "bulb": "통마늘"}
SIX = ("onion", "clove", "apple", "pear", "beef", "pork")
KNOT = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "d37": 37, "d45": 45}


def ape(p, y) -> np.ndarray:
    return np.abs(np.expm1(np.asarray(p, float) - np.asarray(y, float))) * 100


def boot(block, d, n: int = 20000, seed: int = 12) -> tuple[float, float, float]:
    """정답 달을 덩어리로 다시 뽑은 평균 차이의 90% 구간과 양쪽 p값."""
    s = pd.DataFrame({"b": np.asarray(block), "d": np.asarray(d, float)}).groupby("b").d.agg(["sum", "size"]).to_numpy(float)
    if len(s) < 3:
        return np.nan, np.nan, np.nan
    r, m = np.random.default_rng(seed), []
    for _ in range(max(1, n // 2000)):                       # 끝자리가 난수에 흔들리지 않게 2만 번(2차 독립 검증에서 고침)
        i = r.integers(0, len(s), (2000, len(s)))
        m.append(s[i, 0].sum(1) / s[i, 1].sum(1))
    m = np.concatenate(m)
    p = 2 * min((m >= 0).mean(), (m <= 0).mean())
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95)), float(min(max(p, 1 / n), 1))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    o, out, top = np.argsort(p), np.full(len(p), np.nan), 0.0
    k = int(np.isfinite(p).sum())
    for r, i in enumerate(o[:k]):
        top = max(top, min(1.0, p[i] * (k - r)))
        out[i] = top
    return out


def judge(cand, ref, y, block, long: int = 1) -> dict:
    """계획의 판정 기준. block: 정답 달(YYYY-MM). long: 3·6개월처럼 정답이 겹치면 여섯 달 덩어리."""
    a, b, block = ape(cand, y), ape(ref, y), pd.Series(np.asarray(block).astype(str))
    d = a - b
    lo, hi, p = boot(block if long == 1 else pd.PeriodIndex(block, freq="M").map(lambda m: m.ordinal // long), d)
    yr = pd.Series(d).groupby(block.str[:4].to_numpy()).mean()
    top = lambda v: float(np.sort(v)[-max(1, len(v) // 10):].mean())
    rel = float((1 - a.mean() / b.mean()) * 100)
    out = {"n": len(a), "months": block.nunique(), "cand": float(a.mean()), "ref": float(b.mean()), "gain_pct": rel, "ci_low": lo, "ci_high": hi, "p": p, "years_won": f"{int((yr < 0).sum())}/{len(yr)}", "worst10_cand": top(a), "worst10_ref": top(b)}
    ok = hi < 0 and (yr < 0).sum() * 2 > len(yr) and out["worst10_cand"] <= 1.05 * out["worst10_ref"]
    out["raw_decision"] = "채택 후보" if ok and rel >= 5 else "작은 개선" if ok else "보류" if rel > 0 else "기각"
    return out


def full(p, y, now=None, block=None) -> dict:
    """지시문 15절의 지표. 원 단위가 필요한 MAE·RMSE·WAPE는 가격 수준에서 센다."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    e, P, Y = ape(p, y), np.exp(p), np.exp(y)
    out = {"n": len(e), "mape": e.mean(), "mae": np.abs(P - Y).mean(), "rmse": np.sqrt(((P - Y) ** 2).mean()), "wape": np.abs(P - Y).sum() / Y.sum() * 100, "median": np.median(e), "p90": np.quantile(e, 0.9), "p95": np.quantile(e, 0.95), "worst10": np.sort(e)[-max(1, len(e) // 10):].mean(), "bias": (np.expm1(p - y)).mean() * 100}
    if now is not None:
        now = np.asarray(now, float)
        m = np.abs(y - now) > 1e-6
        out["direction"] = (np.sign(p - now)[m] == np.sign(y - now)[m]).mean() * 100
        big = np.abs(np.expm1(y - now)) >= 0.2
        out["n_jump20"], out["mape_jump20"] = int(big.sum()), e[big].mean() if big.any() else np.nan
    if block is not None:
        out["months"] = len(set(np.asarray(block).astype(str)))
    return out


def view22(q: pd.DataFrame, col: str = "date", keys=("key",)) -> pd.DataFrame:
    """달마다 22일까지의 마지막 줄(23일 오전 9시에 아는 값). 22일보다 열흘 넘게 묵은 줄은 뺀다."""
    d = pd.to_datetime(q[col])
    z = q[(d.dt.day <= 22) & (d.dt.day >= 12)].assign(_m=d.dt.to_period("M"))
    return z.sort_values(col).drop_duplicates([*keys, "_m"], keep="last").drop(columns="_m")


def view_end(q: pd.DataFrame, col: str = "date", keys=("key",)) -> pd.DataFrame:
    d = pd.to_datetime(q[col])
    z = q[d.dt.day >= 25].assign(_m=d.dt.to_period("M"))
    return z.sort_values(col).drop_duplicates([*keys, "_m"], keep="last").drop(columns="_m")
