"""7차 공통 자료: 품목마다 일별 가격 줄, 공식 월 가격, 평년 계절 움직임.

값은 모두 로그 가격이다. 농산물은 aT 5개 도시 중도매 상품 가격(도매가), 한우·돼지는 경락가다.
한우·돼지는 출처와 정의가 다른 구간(era)을 잇되 값은 섞지 않는다. 공식 정의와 다른 구간(same=False)은 지난달의 공식 월 가격과
일별 평균의 비율로 수준만 맞춘다(그달 1일에 이미 아는 값). 구간을 넘는 변화율은 만들지 않는다.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / n) for n in ("r6", "r5", "r4", "r3", "r2"))]

CROPS, LIVE = ("onion", "clove", "apple", "pear"), ("pork", "beef")
DAILY = CROPS + LIVE
SERIES = ("onion", "bulb", "clove", "apple", "pear", "beef", "pork")
RAW = {"onion": "onion", "clove": "garlic", "apple": "apple", "pear": "pear"}
KO = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
SMALL = 0.2  # 마릿수가 최근 60거래일 중앙값의 이 비율에 못 미치는 날은 뺀다(3차에서 정한 값)
# (구간, 첫날, 끝날, 원자료 폴더, 공식 정의와 같은가)
ERAS = {
    "pork": (("k1", "2010-10-01", "2015-01-31", "kmta_daily", True), ("mid", "2015-02-01", "2019-06-30", "ekape_auction", False),
             ("a2", "2019-07-01", "2021-10-31", "kmta_daily", True), ("a2", "2021-11-01", "2099-12-31", "ekape_auction_recent", True)),
    "beef": (("k1", "2010-10-01", "2015-02-28", "kmta_daily", False), ("mid", "2015-03-01", "2022-12-31", "ekape_auction", False),
             ("new", "2023-01-01", "2099-12-31", "ekape_auction_recent", True)),
}
HEAD_FROM = {"pork": "2022-01", "beef": "2023-04"}  # 대표 기간의 첫 달. 농산물은 2022-01
HEAD_TO = "2026-11"


def head_from(item: str) -> str:
    return HEAD_FROM.get(item, "2022-01")


@cache
def official(data_dir: Path) -> dict[str, pd.Series]:
    """화면에 나오는 월 도매가·경락가(로그) 일곱 줄."""
    import base_monthly as B

    return B.prices(data_dir)


@cache
def carried(data_dir: Path) -> frozenset:
    """통마늘 조사가 없어 앞 값을 이은 달. 채점하지 않는다."""
    import base_monthly as B

    return frozenset(B.carried(data_dir))


def normal(known: pd.Series, month: pd.Period) -> float:
    from farmprice.model.forecast import _normal_price

    return _normal_price(known[known.index < month], month)


@cache
def crop_days(data_dir: Path, item: str) -> pd.DataFrame:
    """주 품종의 일별 줄. x는 공식 집계(5개 도시 산술 평균)의 로그, mid·seoul·spread는 2차 특징의 재료."""
    import daily as D
    import official as O

    raw = RAW[item]
    d = D.load(data_dir, raw)
    s = O.series(data_dir, raw)[O.group_of(raw, 1)]
    d = d.assign(price=np.log(s).reindex(d.index)).dropna(subset=["price"])
    return d.assign(x=d.price, x_raw=d.price, heads=1.0, era="aT", same=True)


@cache
def live_days(data_dir: Path, item: str) -> pd.DataFrame:
    """한우·돼지 일별 경락가. won(원/kg), heads, era, same, x_raw(로그), x(수준을 맞춘 로그)."""
    import fetch_kmta_daily as K
    import livestock_r3 as L3

    parts = []
    for era, first, last, folder, same in ERAS[item]:
        if folder == "kmta_daily":
            d = K.load(data_dir / "raw" / folder, item).rename(columns={"price": "won"})[["won", "heads"]]
        else:
            d = L3.series(L3.raw(data_dir / "raw" / folder / item), item)[["won", "heads"]]
        parts.append(d[(d.index >= first) & (d.index <= last)].assign(era=era, same=same))
    d = pd.concat(parts).sort_index()
    d = d[~d.index.duplicated(keep="last")]
    usual = d.groupby("era").heads.transform(lambda h: h.rolling(60, min_periods=20).median().shift(1))
    d = d[~(d.heads < SMALL * usual)]
    month, off = d.index.to_period("M"), official(data_dir)[item]
    key = [d.era.to_numpy(), month]
    mean = np.log((d.won * d.heads).groupby(key).sum() / d.heads.groupby(key).sum())
    size = d.groupby(key).size()
    shift = [0.0 if s else (off.get(m - 1, np.nan) - mean[e, m - 1] if size.get((e, m - 1), 0) >= 10 else np.nan) for e, m, s in zip(d.era, month, d.same)]
    d = d.assign(shift=shift, x_raw=np.log(d.won))
    return d.assign(x=d.x_raw + d["shift"], price=d.x_raw).dropna(subset=["x"])


def days(data_dir: Path, item: str) -> pd.DataFrame:
    return crop_days(data_dir, item) if item in CROPS else live_days(data_dir, item)


def main_group(item: str, month: int) -> bool:
    """그달의 공식 가격이 일별 줄과 같은 품종인가(사과 8~10월, 배 8월은 아니다)."""
    import official as O

    return item in LIVE or O.group_of(RAW[item], month) == O.group_of(RAW[item], 1)


def ape(pred, actual) -> np.ndarray:
    """로그 예측과 로그 정답의 절대 백분율 오차(%)."""
    return np.abs(np.exp(np.asarray(pred, float) - np.asarray(actual, float)) - 1) * 100
