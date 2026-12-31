"""15차 공통: 경로, 달력(영업일·명절), 판정, 실험 기록. 기준일은 매월 23일 오전 9시(22일까지의 자료)."""

from __future__ import annotations

import csv
import datetime as dt
import functools
import os
import sys
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE.parent
os.environ.setdefault("FARMPRICE_W", "/home/user/w")
os.environ.setdefault("FARMPRICE_RAW", "/home/user/w/pdata/raw")
sys.path[:0] = [str(HERE), str(R / "r12")]
from common12 import KO, RAW, SIX, W, ape, boot, full, holm, judge  # noqa: E402, F401

OUT = Path(os.environ.get("FARMPRICE_OUT15", W / "r15"))
OUT.mkdir(parents=True, exist_ok=True)
DEV, DEV1, DEV2, HEAD = ("2016-01", "2021-12"), ("2016-01", "2018-12"), ("2019-01", "2021-12"), ("2022-01", "2026-11")
P = lambda s: pd.Period(s, "M")
D = pd.Timedelta(days=1)

# 나중에 정해진 쉬는 날과 발표일. 발표 전의 기준일에서는 평일로 센다.
LATE = {"2015-08-14": "2015-08-04", "2016-05-06": "2016-04-28", "2017-05-09": "2017-03-15", "2017-10-02": "2017-09-05", "2020-08-17": "2020-07-21", "2023-10-02": "2023-09-05", "2024-10-01": "2024-09-03", "2025-01-27": "2025-01-14", "2025-06-03": "2025-04-08", "2026-05-01": "2026-04-28", "2026-07-17": "2026-02-15"}   # 2026년 두 줄의 발표일은 어림(늦게 잡음)
SEOL = {2004: "01-22", 2005: "02-09", 2006: "01-29", 2007: "02-18", 2008: "02-07", 2009: "01-26", 2010: "02-14", 2011: "02-03", 2012: "01-23", 2013: "02-10", 2014: "01-31", 2015: "02-19", 2016: "02-08", 2017: "01-28", 2018: "02-16", 2019: "02-05", 2020: "01-25", 2021: "02-12", 2022: "02-01", 2023: "01-22", 2024: "02-10", 2025: "01-29", 2026: "02-17", 2027: "02-07", 2028: "01-27"}
CHUS = {2004: "09-28", 2005: "09-18", 2006: "10-06", 2007: "09-25", 2008: "09-14", 2009: "10-03", 2010: "09-22", 2011: "09-12", 2012: "09-30", 2013: "09-19", 2014: "09-08", 2015: "09-27", 2016: "09-15", 2017: "10-04", 2018: "09-24", 2019: "09-13", 2020: "10-01", 2021: "09-21", 2022: "09-10", 2023: "09-29", 2024: "09-17", 2025: "10-06", 2026: "09-25", 2027: "09-15", 2028: "10-03"}
FEAST = pd.DatetimeIndex(sorted(pd.Timestamp(f"{y}-{d}") for t in (SEOL, CHUS) for y, d in t.items()))
SEOLS = pd.DatetimeIndex([pd.Timestamp(f"{y}-{d}") for y, d in SEOL.items()])
CHUSS = pd.DatetimeIndex([pd.Timestamp(f"{y}-{d}") for y, d in CHUS.items()])
_KR = holidays.country_holidays("KR", years=range(2003, 2029))
OFF = {pd.Timestamp(d) for d in _KR}


@functools.lru_cache(maxsize=None)
def calendar(m: pd.Period, asof: pd.Timestamp | None = None) -> dict:
    """그 달의 평일(쉬는 날 뺌), 토요일, 명절 앞 28일에 든 영업일, 명절 뒤 14일에 든 영업일, 말복까지 등. asof까지 발표된 쉬는 날만."""
    days = pd.date_range(m.start_time, m.end_time.normalize())
    off = [d in OFF and not (asof is not None and str(d.date()) in LATE and pd.Timestamp(LATE[str(d.date())]) > asof) for d in days]
    wd = np.array([d.weekday() < 5 and not o for d, o in zip(days, off)])
    sat = np.array([d.weekday() == 5 and not o for d, o in zip(days, off)])
    out = {"wd": int(wd.sum()), "sat": int(sat.sum()), "n": len(days)}
    for n, F in (("seol", SEOLS), ("chus", CHUSS)):
        gap = np.array([min(((f - d).days for f in F if f >= d), default=999) for d in days])
        aft = np.array([min(((d - f).days for f in F if d > f), default=999) for d in days])
        out[f"pre_{n}"] = int((wd & (gap <= 28) & (gap > 1)).sum())
        out[f"post_{n}"] = int((wd & (aft <= 21)).sum())
    return out


def origin(m: pd.Period) -> pd.Timestamp:
    return m.start_time + 21 * D


def log(part: str, name: str, period: str, metric: str, value: float, note: str = "") -> None:
    p = OUT / "experiments15.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["at", "part", "name", "period", "metric", "value", "note"])
        w.writerow([dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), part, name, period, metric, round(float(value), 5), note])


def without_top2(cand, ref, y, block) -> float:
    d = pd.DataFrame({"b": np.asarray(block).astype(str), "c": ape(cand, y), "r": ape(ref, y)})
    m = (d.c - d.r).groupby(d.b).sum().nsmallest(2).index
    d = d[~d.b.isin(m)]
    return float((1 - d.c.mean() / d.r.mean()) * 100)


def state(j: dict, p_holm: float, drop2: float) -> str:
    if j["gain_pct"] <= 0:
        return "REJECTED"
    if not j["ci_high"] < 0:
        return "INCONCLUSIVE"
    return "BACKTEST_PASSED" if j["raw_decision"] == "채택 후보" and p_holm < 0.1 and drop2 > 0 else "EXPERIMENTAL"
