"""aT 공식 월평균을 일별 가격으로 똑같이 다시 만들고, 예측일마다 이미 정해진 부분과 남은 부분을 나눈다.

공식 월평균은 도시·품종마다 일별 가격의 단순 평균이다(BASELINE_AUDIT.md에서 5,000여 도시-달이 모두 일치).
운영 코드는 그 값을 품종 → 도시 순으로 평균하므로, 날마다 같은 순서로 평균한 값(index)의 달 평균이 화면의 월평균과 같다.
사과 8월은 쓰가루, 9·10월은 홍로, 배 8월은 원황으로 조사 품종이 바뀐다. 다른 품종의 가격은 이어 붙이지 않는다.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model.panel import WHOLESALE_VARIETIES, build_panel, load_raw

ITEMS = ("onion", "garlic", "apple", "pear")
CITIES = ("1101", "2100", "2200", "2401", "2501")
MIN_DAYS = 5  # 조사일이 이보다 적은 달은 채점하지 않는다


def varieties(item: str, month: int) -> tuple[str, ...]:
    return (fr.variety_of(item, month),) if item in fr.ITEMS else WHOLESALE_VARIETIES[item]


def group_of(item: str, month: int) -> str:
    """그달 공식 가격이 쓰는 품종 묶음. 묶음이 같은 달끼리만 가격 변화를 잰다."""
    return fr.variety_of(item, month) if item in fr.ITEMS else "main"


def daily_by_city(raw: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    """날짜 × 도시 가격(원/kg). 도시 안에서 품종을 단순 평균한다."""
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    d = raw[(raw.se_nm == "중도매") & (raw.grd_nm == "상품") & (raw.unit == "kg") & raw.vrty_nm.isin(names)
            & raw.sgg_cd.astype(str).isin(CITIES)]
    d = d.assign(p=num(d.exmn_dd_avg_prc) / num(d.unit_sz), date=pd.to_datetime(d.exmn_ymd.astype(str)))
    d = d[d.p > 0]
    if "깐마늘(국산)" in names:  # 2018-01에는 옛 품종과 새 품종이 겹친다. 운영 코드처럼 옛 품종이 있는 달은 옛 품종만 쓴다
        month = d.date.dt.to_period("M")
        old = month[d.vrty_nm == "깐마늘(국산)"].unique()
        d = d[(d.vrty_nm == "깐마늘(국산)") | ~month.isin(old)]
    return d.groupby(["date", "sgg_cd"]).p.mean().unstack().sort_index()


def index_of(city: pd.DataFrame) -> pd.Series:
    """날마다 5개 도시 평균. 빠진 도시는 앞 조사 가격을 다섯 번까지 잇는다(그날까지의 자료만)."""
    filled = city.ffill(limit=5)
    return filled.mean(axis=1)[(city.notna().sum(axis=1) >= 3) & (filled.notna().sum(axis=1) == city.shape[1])].rename("price")


@lru_cache(maxsize=None)
def series(data_dir: Path, item: str) -> dict[str, pd.Series]:
    """품종 묶음마다 일별 가격(원/kg)."""
    raw = load_raw(data_dir, "region_price", item)
    return {group_of(item, m): index_of(daily_by_city(raw, varieties(item, m))) for m in range(1, 13)}


@lru_cache(maxsize=None)
def cities(data_dir: Path, item: str) -> pd.DataFrame:
    """주 품종의 날짜 × 도시 로그 가격."""
    main = group_of(item, 1)
    city = daily_by_city(load_raw(data_dir, "region_price", item), varieties(item, 1))
    return np.log(city.ffill(limit=5)).reindex(series(data_dir, item)[main].index)


@lru_cache(maxsize=None)
def official(data_dir: Path) -> dict[str, pd.Series]:
    """운영 모델이 맞히는 월 도매가(로그). 화면에 나오는 값이다."""
    panel = build_panel(data_dir, weather=False)
    out = {i: fc.CropModel(panel, i, "wholesale").prices for i in ("onion", "garlic")}
    return out | {i: np.log(fr.load_prices(data_dir, i)) for i in fr.ITEMS}


def rebuilt(data_dir: Path, item: str) -> pd.Series:
    """날마다 품종을 평균한 줄의 달 평균(로그). 두 품종이 함께 조사되는 달(양파 4월, 깐마늘 6·7월)은 공식 값과 다르다.

    공식 값은 품종마다 달 평균을 낸 뒤 품종을 평균한다. 당월 예측(now.Month)은 그 순서로 더한다."""
    parts = []
    for name, s in series(data_dir, item).items():
        month = s.index.to_period("M")
        use = np.array([group_of(item, m) == name for m in month.month])
        g = s[use].groupby(month[use])
        parts.append(np.log(g.mean())[g.size() >= MIN_DAYS])
    return pd.concat(parts).sort_index()


@lru_cache(maxsize=None)
def days_off() -> frozenset:
    """예측일에 이미 알려진 공휴일. 갑자기 정해지는 임시공휴일은 뺀다."""
    kr = holidays.country_holidays("KR", years=range(2010, 2029), language="ko")
    return frozenset(d for d, name in kr.items() if "임시" not in name)


def days_left(day: pd.Timestamp) -> int:
    """그달에 남은 예상 조사일 수(평일에서 알려진 공휴일을 뺀 수)."""
    rest = pd.bdate_range(day + pd.Timedelta(days=1), day.to_period("M").end_time.normalize())
    off = days_off()
    return sum(d.date() not in off for d in rest)


def month_state(s: pd.Series) -> pd.DataFrame:
    """날마다: seen(이번 달 조사된 날 수), total(그 가격의 합), left(남은 예상 조사일), rest(남은 날의 실제 평균, 정답)."""
    month = s.index.to_period("M")
    g = s.groupby(month)
    seen, total = g.cumcount() + 1, g.cumsum()
    n, whole = g.transform("size"), g.transform("sum")
    after = n - seen
    out = pd.DataFrame({"seen": seen, "total": total, "left": [days_left(d) for d in s.index],
                        "rest": ((whole - total) / after.where(after > 0)), "after": after}, index=s.index)
    out.loc[month == month[-1], ["rest", "after"]] = np.nan  # 끝나지 않은 달은 정답이 없다
    return out
