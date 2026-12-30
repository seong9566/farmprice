"""14차 공통: 경로, 기간, 판정(12차 함수), 실험 기록, 한 달을 넷으로 나눈 시간 눈금.

시간 눈금 t = 해*48 + (달-1)*4 + q. q0=1~7일, q1=8~15일, q2=16~22일, q3=23일~말일. 매월 23일 오전 9시의 예측은 q2까지 안다.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE.parent
sys.path[:0] = [str(HERE), str(R / "r13"), str(R / "r12"), str(R / "r10"), str(R / "r8"), str(R / "r2")]
from common12 import KO, RAW, SIX, W, ape, boot, full, holm, judge  # noqa: E402, F401

RAW14 = Path(os.environ.get("FARMPRICE_RAW14", "/home/user/w/r14/raw"))
MEX = Path(os.environ.get("FARMPRICE_MEX", "/home/user/admingarageos/sniim-datos"))
USA = Path(os.environ.get("FARMPRICE_USA", "/home/user/Tlayem/specialty-crop-margin-tracker"))
OUT = W / "r14"
OUT.mkdir(parents=True, exist_ok=True)
A, A2, C = ("2016-01", "2021-12"), ("2019-01", "2021-12"), ("2022-01", "2026-11")


def tix(d) -> np.ndarray:
    d = pd.DatetimeIndex(d)
    return (d.year * 48 + (d.month - 1) * 4 + np.searchsorted([7, 15, 22], d.day, side="left")).to_numpy()


def month_of(t) -> pd.PeriodIndex:
    t = np.asarray(t)
    return pd.PeriodIndex.from_ordinals(t // 4 - 1970 * 12, freq="M")


def log(part: str, name: str, period: str, metric: str, value: float, note: str = "") -> None:
    p = OUT / "experiments14.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["at", "part", "name", "period", "metric", "value", "note"])
        w.writerow([dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), part, name, period, metric, round(float(value), 5), note])


def without_top2(cand, ref, y, block) -> float:
    """가장 좋아진 두 달을 뺀 상대 개선(%)."""
    d = pd.DataFrame({"b": np.asarray(block), "c": ape(cand, y), "r": ape(ref, y)})
    m = (d.c - d.r).groupby(d.b).sum().nsmallest(2).index
    d = d[~d.b.isin(m)]
    return float((1 - d.c.mean() / d.r.mean()) * 100)


def state(j: dict, p_holm: float, drop2: float) -> str:
    """계획 3절의 판정."""
    if j["gain_pct"] <= 0:
        return "REJECTED"
    if not j["ci_high"] < 0:
        return "INCONCLUSIVE"
    ok = j["raw_decision"] == "채택 후보" and p_holm < 0.1 and drop2 > 0
    return "BACKTEST_PASSED" if ok else "EXPERIMENTAL"
