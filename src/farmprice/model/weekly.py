"""월 가격이 나오기 전에 일별 가격으로 이번 달 가격을 미리 본다.

양파·깐마늘 도매가와 소매가에 쓴다. 한우·돼지는 시험(scripts/compare_weekly.py)에서 나아지지 않았고,
통마늘은 일별 가격이 없다.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from farmprice.model.panel import WHOLESALE_VARIETIES

DAYS = (8, 15, 22, 28)  # 매주 이 날까지의 가격으로 바꾼다. 매일 바꾸면 하루 가격에 예측이 흔들린다
WINDOW = 7
SOURCES = {"wholesale": "region_price", "retail": "retail_price"}  # 시장별 일별 가격 원본


def daily_retail(raw: pd.DataFrame) -> pd.DataFrame:
    """조사 단위(품종·등급·지역)별 일별 소매가(로그)."""
    number = lambda s: pd.to_numeric(s, errors="coerce")
    raw = raw[raw.se_nm == "소매"].assign(p=number(raw.exmn_dd_prc) / number(raw.unit_sz))
    raw = raw[raw.p > 0]
    day = pd.DataFrame({
        "key": raw.vrty_nm + "|" + raw.grd_nm + "|" + raw.sgg_cd.astype(str),
        "date": pd.to_datetime(raw.exmn_ymd.astype(str)), "p": np.log(raw.p)})
    return day.groupby(["key", "date"]).p.mean().reset_index()


def daily_wholesale(raw: pd.DataFrame, item: str) -> pd.DataFrame:
    """월 도매가와 같은 품종·등급(상품)의 도시별 일별 중도매가(로그)."""
    number = lambda s: pd.to_numeric(s, errors="coerce")
    raw = raw[(raw.se_nm == "중도매") & (raw.grd_nm == "상품") & (raw.unit == "kg")
              & raw.vrty_nm.isin(WHOLESALE_VARIETIES[item])]
    raw = raw.assign(p=number(raw.exmn_dd_avg_prc) / number(raw.unit_sz))
    raw = raw[raw.p > 0]
    day = pd.DataFrame({"key": raw.vrty_nm + "|" + raw.sgg_cd.astype(str),
                        "date": pd.to_datetime(raw.exmn_ymd.astype(str)), "p": np.log(raw.p)})
    return day.groupby(["key", "date"]).p.mean().reset_index()


def daily_prices(raw: pd.DataFrame, item: str, market: str) -> pd.DataFrame:
    return daily_retail(raw) if market == "retail" else daily_wholesale(raw, item)


def recent_moves(day: pd.DataFrame, on: int) -> pd.Series:
    """cut 달 평균에 비해 다음 달 on일까지 최근 7일이 얼마나 다른지(로그). 같은 조사 단위끼리 비교한다."""
    month = day.date.dt.to_period("M")
    before = day.p.groupby([day.key, month]).mean()
    d = day.date.dt.day
    use = (d <= on) & (d > on - WINDOW)
    now = day.p[use].groupby([day.key[use], month[use] - 1]).mean()
    return (now - before).dropna().groupby(level=1).mean()


def usable_day(cut: pd.Period, today: date) -> int | None:
    """cut 다음 달에서 이미 지나간 마지막 기준일. 아직 없으면 None."""
    running = pd.Period(today, freq="M")
    if running > cut + 1:
        return DAYS[-1]
    passed = [d for d in DAYS if running == cut + 1 and d < today.day]
    return max(passed, default=None)


def latest_move(day: pd.DataFrame, cut: pd.Period, today: date) -> tuple[int, float] | None:
    """(기준일, cut 달보다 오른 정도). 기준일 전이거나 그 주 조사가 없으면 None."""
    on = usable_day(cut, today)
    if on is None:
        return None
    move = recent_moves(day, on).get(cut)
    return None if move is None else (on, float(move))
