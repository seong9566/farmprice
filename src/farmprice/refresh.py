"""양파·마늘 예측 자동 갱신: 새로 받기 → 예측할 해와 기준 달 고르기 → 예측 → 이상한 값 막기.

GitHub Actions(.github/workflows/refresh-forecast.yml)가 매일 실행한다. 새 달 가격이 나온 날과
소매가 기준일(매달 8, 15, 22, 28일) 다음 날에만 결과가 바뀐다. 사람이 채워야 하는 숫자가 없거나 가격이
이상하면 RefreshError로 멈춰서 공개된 예측을 그대로 둔다.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd

from farmprice.collectors import COLLECTORS
from farmprice.config import Settings
from farmprice.items import get_item
from farmprice.model import forecast as fc
from farmprice.model import weekly
from farmprice.model.panel import load_raw
from farmprice.storage import raw_path, save_records

PRICE_START = 2010  # 품종·도시를 고르는 기준이 전체 기간이라 줄이면 안 된다
IMPORT_YEARS = fc.NORMAL_YEARS + 1
MAX_REVISION = 0.10  # 이미 공개한 달의 가격이 이보다 많이 바뀌면 사람이 확인한다
MAX_JUMP = 3.0  # 한 달 사이 가격이 이 배수를 넘게 움직이면 사람이 확인한다


class RefreshError(ValueError):
    """사람이 확인하거나 채워야 해서 갱신을 멈춘 이유."""


def collect_all(settings: Settings, today: date) -> None:
    last = pd.Period(today, freq="M") - 1
    starts = {
        "monthly_price": date(PRICE_START, 1, 1),
        "customs_trade": date(last.year - IMPORT_YEARS, 1, 1),
        "kosis_area": date(PRICE_START, 1, 1),
        "retail_price": (last - 1).start_time.date(),  # 월 가격이 한 달 늦어도 비교할 달이 있게
    }
    for source, start in starts.items():
        end = today if source == "retail_price" else last.end_time.date()
        for key in fc.ITEMS:
            records = COLLECTORS[source](settings).collect(get_item(key), start, end).records
            if not records:
                raise RefreshError(f"{source}/{key}: 받은 자료가 없습니다")
            path = raw_path(settings.data_dir, source, key, start.isoformat(), end.isoformat())
            print(f"[{source}/{key}] {save_records(path, records)}건")


def recent_moves(data_dir: Path, cut: pd.Period, today: date) -> dict[tuple[str, str], float]:
    """월 가격이 나온 달 뒤로 최근 소매가가 오른 정도(로그). 기준일이 안 됐으면 빈 값이다."""
    out = {}
    for item in fc.ITEMS:
        found = weekly.latest_move(load_raw(data_dir, "retail_price", item), cut, today)
        if found is None:
            continue
        on, move = found
        if abs(move) > math.log(MAX_JUMP):
            raise RefreshError(f"{item} 최근 소매가가 {cut} 평균의 {math.exp(move):.1f}배입니다")
        print(f"[{item}] {cut + 1} {on}일까지 소매가: {cut} 평균보다 {(math.exp(move) - 1) * 100:+.1f}%")
        out[item, weekly.MARKET] = move
    return out


def latest_cut(panel: pd.DataFrame, today: date) -> pd.Period:
    """네 가격(양파·마늘 × 도매·소매)이 모두 나온 마지막 달. 끝나지 않은 이번 달은 쓰지 않는다."""
    done = panel[panel.month < pd.Period(today, freq="M")]
    return min(
        done[done["item"] == item].dropna(subset=[market]).month.max()
        for item in fc.ITEMS for market in fc.MARKETS
    )


def choose_year(panel: pd.DataFrame, cut: pd.Period) -> int:
    """기준 달로 예측할 해. 11월 가격이 나오면 다음 해로 넘어간다."""
    if cut.month < 11:
        year = cut.year
    elif all(_has_outlook(panel, item, cut.year + 1) for item in fc.ITEMS):
        year = cut.year + 1
    elif cut.month == 11:
        return cut.year  # 12월호가 아직 없으면 그해 예측을 이어 간다
    else:
        raise RefreshError(
            f"{cut.year + 1}년산 재배면적 전망(krei_december.csv)이나 {cut.year}년 생산량이 없습니다")
    if cut >= fc.ym(year, fc.PRODUCTION_KNOWN):
        for item in fc.ITEMS:
            if year not in fc.Supply.from_panel(panel, item).production.index:
                raise RefreshError(
                    f"{year}년 {item} 생산량이 KOSIS에 없습니다. supply_supplement.csv에 발표 값을 넣어 주세요")
    return year


def _has_outlook(panel: pd.DataFrame, item: str, year: int) -> bool:
    try:
        fc.Supply.from_panel(panel, item).expected_gap(year)
        return True
    except ValueError:
        return False


def check_against_published(panel: pd.DataFrame, cut: pd.Period, history: Path) -> None:
    """이미 공개한 지난 가격과 비교해 잘못 받은 자료가 웹에 나가지 않게 한다."""
    old = pd.read_csv(history)
    old["month"] = pd.PeriodIndex(old.month, freq="M")
    if cut < old.month.max():
        raise RefreshError(f"받은 가격이 {cut}까지라 공개된 {old.month.max()}보다 오래됐습니다")
    merged = old.merge(panel, on=["item", "month"], how="left", suffixes=("_old", ""))
    for market in fc.MARKETS:
        change = (merged[market] / merged[f"{market}_old"] - 1).abs()
        bad = merged[~(change <= MAX_REVISION)]  # 빈칸도 걸린다
        if len(bad):
            row = bad.iloc[0]
            raise RefreshError(
                f"공개된 가격과 크게 다릅니다: {row['item']} {row.month} {market} "
                f"{row[f'{market}_old']} → {row[market]} (모두 {len(bad)}건)")
    for item in fc.ITEMS:
        prices = panel[(panel["item"] == item) & (panel.month <= cut)].set_index("month")
        for market in fc.MARKETS:
            ratio = (prices[market] / prices[market].shift())[prices.index > old.month.max()]
            if ((ratio > MAX_JUMP) | (ratio < 1 / MAX_JUMP)).any():
                raise RefreshError(f"{item} {market} 가격이 한 달 사이 {MAX_JUMP:.0f}배 넘게 움직였습니다")
