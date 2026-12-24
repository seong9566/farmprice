"""월 가격이 나오기 전에 일별 가격으로 이번 달 가격을 미리 본다.

양파·깐마늘 도매가와 소매가에 쓴다. 한우·돼지는 시험(scripts/compare_weekly.py)에서 나아지지 않았고,
통마늘은 일별 가격이 없다.

값이 둘이다. recent_moves는 다음 달부터의 예측이 출발할 최근 수준이고, month_so_far는 화면에 보일 이번 달
평균이다(도매가만, 시험은 scripts/compare_month_so_far.py).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from farmprice.model.panel import WHOLESALE_VARIETIES

DAYS = (8, 15, 22, 28)  # 매주 이 날까지의 가격으로 바꾼다. 매일 바꾸면 하루 가격에 예측이 흔들린다
WINDOW = 7
CITIES = ("1101", "2100", "2200", "2401", "2501")  # 월 도매가를 내는 다섯 도시(서울·부산·대구·광주·대전)
ENDED = 3  # 이 달의 마지막 조사일 몇 번에 빠진 품종은 조사가 끝난 것으로 본다(햇양파로 바뀌는 4월 등)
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


def last_day(cut: pd.Period, today: date) -> date | None:
    """cut 다음 달에서 쓸 수 있는 마지막 날. 그 달이 끝났으면 말일, 아니면 지나간 기준일이다."""
    on = usable_day(cut, today)
    if on is None:
        return None
    month = cut + 1
    return month.end_time.date() if pd.Period(today, freq="M") > month else date(month.year, month.month, on)


def month_so_far(day: pd.DataFrame, upto: date) -> float | None:
    """upto가 속한 달의 평균 도매가 어림(로그). 다섯 도시가 다 있지 않으면 None.

    aT 월평균은 도시·품종마다 그달 조사 가격의 단순 평균이고, 그것을 도시 안 품종, 도시 순으로 평균한다.
    그래서 조사된 날은 그대로 더하고 남은 평일만 가장 최근 가격으로 채운다. 달이 끝났으면 월평균과 같다.
    공휴일은 세지 않는다. 명절이 낀 달은 남은 날을 며칠 많이 세지만 차이가 작았다.
    """
    end = pd.Timestamp(upto)
    seen = day[(day.date.dt.to_period("M") == end.to_period("M")) & (day.date <= end)].sort_values("date")
    if seen.empty:
        return None
    left = len(pd.bdate_range(end + pd.Timedelta(days=1), end.to_period("M").end_time.normalize()))
    recent = seen.date.drop_duplicates().iloc[-ENDED:].min()
    by_key = seen.groupby("key").agg(total=("p", lambda p: np.exp(p).sum()), n=("p", "size"), last=("p", "last"), date=("date", "last"))
    rest = np.where(by_key.date >= recent, left, 0)
    estimate = (by_key.total + rest * np.exp(by_key["last"])) / (by_key.n + rest)
    city = by_key.index.str.rsplit("|", n=1).str[-1]
    by_city = estimate[city.isin(CITIES)].groupby(city[city.isin(CITIES)]).mean()
    return float(np.log(by_city.mean())) if len(by_city) == len(CITIES) else None
