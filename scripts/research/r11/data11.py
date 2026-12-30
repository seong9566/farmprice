"""11차 자료: 농업관측 월보에서 읽은 행동 기록(ext/*.csv)과 통계를 '그날 알던 값'으로만 꺼내는 함수 모음.

W(작업 폴더, 기본 /home/user/w, 환경변수 FARMPRICE_W) 아래 r10(10차 결과), r11/ext(월보 추출), raw, factors 를 읽는다.
모든 표에는 known(쓸 수 있는 첫날)이 있고, 예측은 known <= 기준일인 줄만 본다. 월보는 발행 다음 날부터 안다고 본다.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(os.environ.get("FARMPRICE_W", "/home/user/w"))
DAY = pd.Timedelta(days=1)
END_MONTHS = (8, 9, 10, 11, 12, 1, 2, 3)  # 저장업체 조사가 있는 달(12·1월은 월보가 없어 비어 있음)


def season_day(d: pd.Timestamp) -> int:
    """그 양파 연산의 7월 1일부터 지난 날수. 조사일이 20일인 해와 월말인 해를 한 자로 잰다."""
    y = d.year if d.month >= 7 else d.year - 1
    return (d - pd.Timestamp(y, 7, 1)).days


@lru_cache
def onion_stock() -> pd.DataFrame:
    """연산 × 조사일의 입고·출고·재고(천 톤). 그해 줄이 있으면 그해 줄, 없으면 이듬해 월보에 실린 전년 줄(known은 실제로 실린 날)."""
    d = pd.concat([pd.read_csv(W / f"r11/ext/onion_stock_{k}.csv") for k in "AB"], ignore_index=True)
    d = d[~d.quote.fillna("").str.startswith("[진행중]")].copy()
    d["pub"], d["as_of"] = pd.to_datetime(d["pub"]), pd.to_datetime(d.as_of, errors="coerce")
    d["known"] = d["pub"] + DAY
    return d


@lru_cache
def release() -> pd.DataFrame:
    """누적 출고율(출고 ÷ 입고). 같은 연산·같은 달은 가장 먼저 알려진 줄 하나."""
    d = onion_stock()
    d = d[d.kind.isin(["this", "last"]) & d.as_of.notna() & d.stock_kt.notna()].copy()
    # 입고량이 표에 없으면 같은 연산의 다른 줄에서 채운다(그날까지 알려진 것 가운데 마지막)
    known_in = onion_stock()
    known_in = known_in[known_in.kind.isin(["this", "last"]) & known_in.in_kt.notna() & (known_in.in_plan != 1)].sort_values("known")
    fill = []
    for r in d.itertuples():
        q = known_in[(known_in.crop_year == r.crop_year) & (known_in.known <= r.known)]
        fill.append(r.in_kt if np.isfinite(r.in_kt) else (q.in_kt.iloc[-1] if len(q) else np.nan))
    d["in_kt"] = fill
    d["sd"] = d.as_of.map(season_day)
    d["m"] = [(x - pd.Timedelta(days=15)).month if x.day < 16 else x.month for x in d.as_of]
    d = d[d.m.isin(END_MONTHS)]
    lose = d.loss_pct.fillna(0) / 100
    d["frac"] = (d.out_kt / d.in_kt).fillna(1 - d.stock_kt / (d.in_kt * (1 - lose)))  # 출고가 안 적힌 달은 재고·감모율에서 되짚음
    return d.sort_values(["known", "kind"], ascending=[True, False]).drop_duplicates(["crop_year", "m"])[["crop_year", "m", "as_of", "sd", "known", "kind", "in_kt", "out_kt", "loss_pct", "stock_kt", "stock_yoy_pct", "frac"]].reset_index(drop=True)


@lru_cache
def onion_behav() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(W / f"r11/ext/onion_behav_{k}.csv") for k in "AB"], ignore_index=True)
    d["pub"] = pd.to_datetime(d["pub"])
    d["known"] = d["pub"] + DAY
    return d


@lru_cache
def pork_text() -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for n in ("outlook", "behav"):
        d = pd.read_csv(W / f"r11/ext/pork_{n}.csv")
        d["pub"] = pd.to_datetime(d["pub"])
        d["known"] = d["pub"] + DAY
        out.append(d)
    return out[0], out[1]


@lru_cache
def factor(item: str, name: str) -> pd.Series:
    """data/factors 월 자료. 색인 = 달, 값, known 은 별도 열이 필요하면 factor_known."""
    d = factor_known(item, name)
    return d.value


@lru_cache
def factor_known(item: str, name: str) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(W / f"factors/{f}.csv") for f in ("import", "cost", "substitute", "demand")], ignore_index=True)
    d = d[(d["item"] == item) & (d.factor == name)].copy()
    d["month"], d["known"] = pd.PeriodIndex(d.month, freq="M"), pd.to_datetime(d.known)
    return d.drop_duplicates("month").set_index("month").sort_index()[["value", "known"]].astype({"value": float})


@lru_cache
def production(item: str = "onion") -> pd.DataFrame:
    """통계청 생산량(톤)·재배면적(ha). 양파 생산량은 7월 하순, 면적은 4월 하순에 안다고 본다."""
    rows = [json.loads(x) for p in (W / f"raw/kosis_area/{item}").glob("*.jsonl") for x in p.open(encoding="utf8")]
    d = pd.DataFrame(rows)
    d = d[(d.C1_NM == "전국") | (d.C1_NM == "계")] if "C1_NM" in d else d
    return d


@lru_cache
def old_pred() -> pd.DataFrame:
    """10차가 만든 기존 여섯 품목의 예측(1~10차)과 정답. 모두 로그 가격."""
    d = pd.read_parquet(W / "r10/old10_pred.parquet")
    d["origin"], d["goal"] = pd.to_datetime(d.origin), d.goal.astype("string")
    return d


def monthly_price(item: str) -> pd.Series:
    """제공 가격과 같은 기준의 월평균 로그 가격(정답 열에서)."""
    d = old_pred()
    d = d[(d["item"] == item) & d.k.notna()].drop_duplicates("goal")
    return pd.Series(d.actual.to_numpy(), pd.PeriodIndex(d.goal, freq="M")).sort_index()


def latest(d: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    return d[d.known <= day]
