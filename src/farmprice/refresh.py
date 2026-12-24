"""예측 자동 갱신: 새로 받기 → 예측할 해와 기준 달 고르기 → 예측 → 이상한 값 막기.

GitHub Actions(.github/workflows/refresh-forecast.yml)가 매일 실행한다. 새 달 가격이 나온 날과
기준일(매달 8, 15, 22, 28일) 다음 날에만 결과가 바뀐다. 한우·돼지·배는 새 달 가격이 나온 날에만 바뀐다. 사람이 채워야 하는 숫자가 없거나 가격이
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
from farmprice.model import fruit as fr
from farmprice.model import livestock as ls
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
    }
    daily = weekly.SOURCES.values()
    starts |= {source: (last - 1).start_time.date() for source in daily}  # 월 가격이 한 달 늦어도 비교할 달이 있게
    for source, start in starts.items():
        end = today if source in daily else last.end_time.date()
        for key in (*fc.ITEMS, "garlic_bulb") if source == "monthly_price" else fc.ITEMS:
            records = COLLECTORS[source](settings).collect(get_item(key), start, end).records
            if not records:
                raise RefreshError(f"{source}/{key}: 받은 자료가 없습니다")
            path = raw_path(settings.data_dir, source, key, start.isoformat(), end.isoformat())
            print(f"[{source}/{key}] {save_records(path, records)}건")


def recent_moves(data_dir: Path, cut: pd.Period, today: date) -> dict[tuple[str, str], float]:
    """월 가격이 나온 달 뒤로 최근 도매가·소매가가 오른 정도(로그). 기준일이 안 됐으면 빈 값이다."""
    out = {}
    for item in fc.ITEMS:
        for market, source in weekly.SOURCES.items():
            day = weekly.daily_prices(load_raw(data_dir, source, item), item, market)
            found = weekly.latest_move(day, cut, today)
            if found is None:
                continue
            on, move = found
            if abs(move) > math.log(MAX_JUMP):
                raise RefreshError(f"{item} {market} 최근 가격이 {cut} 평균의 {math.exp(move):.1f}배입니다")
            print(f"[{item}] {cut + 1} {on}일까지 {market}: {cut} 평균보다 {(math.exp(move) - 1) * 100:+.1f}%")
            out[item, market] = move
    return out


# 지난 해 원본은 캐시에서 다시 쓴다. 매일 모두 받으면 900건이 넘어 하루 한도에 걸릴 수 있다.
LIVESTOCK_STARTS = {"ekape_auction_month": 2005, "ekape_consumer": 2011}
LIVESTOCK_MONTH = {"ekape_auction_month": "reqStartYmd", "ekape_consumer": "standYm"}


def collect_livestock(settings: Settings, today: date) -> None:
    """한 해를 파일 하나로 받는다. 최근 두 해는 고쳐질 수 있어 매번 다시 받는다."""
    last = pd.Period(today, freq="M") - 1
    for source, first_year in LIVESTOCK_STARTS.items():
        for key in ls.ITEMS:
            fetched = 0
            for year in range(first_year, last.year + 1):
                start, end = date(year, 1, 1), min(date(year, 12, 31), last.end_time.date())
                path = raw_path(settings.data_dir, source, key, str(year), "all")
                if path.exists() and year < last.year - 1:
                    continue
                records = COLLECTORS[source](settings).collect(get_item(key), start, end).records
                found = {r[LIVESTOCK_MONTH[source]][:6] for r in records}
                wanted = pd.period_range(start, end, freq="M")
                # 지난달 값은 아직 안 나왔을 수 있다. 그보다 앞이 비면 덜 받은 것이다.
                missing = [str(m) for m in wanted if m != last and m.strftime("%Y%m") not in found]
                if missing:
                    raise RefreshError(f"{source}/{key}: {missing[0]} 자료가 없습니다")
                fetched += save_records(path, records)
            print(f"[{source}/{key}] 새로 {fetched}건")


FRUIT_STARTS = {"monthly_price": PRICE_START, "kosis_area": 2005}


def collect_fruit(settings: Settings, today: date) -> None:
    end = (pd.Period(today, freq="M") - 1).end_time.date()
    for source, first_year in FRUIT_STARTS.items():
        for key in fr.ITEMS:
            start = date(first_year, 1, 1)
            records = COLLECTORS[source](settings).collect(get_item(key), start, end).records
            if not records:
                raise RefreshError(f"{source}/{key}: 받은 자료가 없습니다")
            path = raw_path(settings.data_dir, source, key, start.isoformat(), end.isoformat())
            print(f"[{source}/{key}] {save_records(path, records)}건")
    start = (pd.Period(today, freq="M") - 1).start_time.date()  # 월 가격이 늦으면 지난달이 기준일의 달이다
    for key in fr.ITEMS:  # 배는 매주 다시 예측하지 않지만 이번 달 평균에 쓴다
        records = COLLECTORS["region_price"](settings).collect(get_item(key), start, today).records
        if not records:
            raise RefreshError(f"region_price/{key}: 받은 자료가 없습니다")
        path = raw_path(settings.data_dir, "region_price", key, start.isoformat(), today.isoformat())
        print(f"[region_price/{key}] {save_records(path, records)}건")


def fruit_recent(data_dir: Path, fruit: fr.Fruit, cut: pd.Period, today: date) -> float | None:
    """cut 다음 달의 최근 7일 도매가(로그). 매주 갱신하지 않는 과일이거나 아직 기준일 전이면 None."""
    on = weekly.usable_day(cut, today)
    if fruit.item not in fr.WEEKLY or on is None:
        return None
    day = fr.daily_wholesale(load_raw(data_dir, "region_price", fruit.item), fruit.item)
    now = fr.recent_price(day, on).get(cut + 1)
    if now is None:
        return None
    move = float(now - fruit.prices[cut])
    if abs(move) > math.log(MAX_JUMP):
        raise RefreshError(f"{fruit.item} 최근 도매가가 {cut} 평균의 {math.exp(move):.1f}배입니다")
    print(f"[{fruit.item}] {cut + 1} {on}일까지 도매가: {cut} 평균보다 {(math.exp(move) - 1) * 100:+.1f}%")
    return float(now)


def running_month(day: pd.DataFrame, name: str, before: float, cut: pd.Period, today: date) -> float | None:
    """cut 다음 달의 평균 도매가 어림(로그). 기준일 전이거나 도시가 빠졌으면 None. before는 cut 달 가격(로그)이다."""
    upto = weekly.last_day(cut, today)
    value = None if upto is None else weekly.month_so_far(day, upto)
    if value is None:
        return None
    if abs(value - before) > math.log(MAX_JUMP):
        raise RefreshError(f"{name} {cut + 1} 도매가 어림이 {cut} 평균의 {math.exp(value - before):.1f}배입니다")
    print(f"[{name}] {cut + 1} {upto.day}일까지 조사된 가격으로 본 그달 평균: {math.exp(value):,.0f}원")
    return value


def crop_running(data_dir: Path, panel: pd.DataFrame, cut: pd.Period, today: date) -> dict[tuple[str, str], float]:
    """양파·깐마늘 도매가의 이번 달 평균 어림."""
    out = {}
    for item in fc.ITEMS:
        day = weekly.daily_wholesale(load_raw(data_dir, "region_price", item), item)
        before = math.log(panel[(panel["item"] == item) & (panel.month == cut)].wholesale.iloc[0])
        value = running_month(day, item, before, cut, today)
        if value is not None:
            out[item, "wholesale"] = value
    return out


def fruit_running(data_dir: Path, fruit: fr.Fruit, cut: pd.Period, today: date) -> float | None:
    """사과·배 도매가의 이번 달 평균 어림(로그)."""
    day = fr.daily_wholesale(load_raw(data_dir, "region_price", fruit.item), fruit.item)
    return running_month(day.rename(columns={"city": "key"}), fruit.item, float(fruit.prices[cut]), cut, today)


def fruit_cut(fruits: dict[str, fr.Fruit], today: date) -> pd.Period:
    """두 과일의 가격이 모두 나온 마지막 달. 중간에 빈 달이 있으면 멈춘다."""
    running = pd.Period(today, freq="M")
    done = {item: f.prices.index[f.prices.index < running] for item, f in fruits.items()}
    cut = min(months.max() for months in done.values())
    for item, months in done.items():
        shown = months[(months >= fr.FIRST_MONTH) & (months <= cut)]
        missing = pd.period_range(fr.FIRST_MONTH, cut, freq="M").difference(shown)
        if len(missing):
            raise RefreshError(f"{item}: {missing[0]} 도매가가 없습니다")
    return cut


def fruit_year(fruits: dict[str, fr.Fruit], cut: pd.Period) -> int:
    """기준 달로 예측할 해. 11월 가격이 나오고 다음 해 재배면적 전망이 있으면 다음 해로 넘어간다."""
    if cut.month < 11:
        return cut.year
    if all(math.isfinite(f.supply.planned_area_ha.get(cut.year + 1, math.nan)) for f in fruits.values()):
        return cut.year + 1
    if cut.month == 11:
        return cut.year
    raise RefreshError(f"{cut.year + 1}년 재배면적 전망이 없습니다. fruit_supply.csv에 넣어 주세요")


def check_no_gap(panel: pd.DataFrame, cut: pd.Period) -> None:
    """중간에 빈 달이 있으면 예측이 그 앞을 버려 값이 달라지므로 멈춘다."""
    for item in ls.ITEMS:
        for market in ls.MARKETS:
            months = panel[(panel["item"] == item) & (panel.month <= cut)].dropna(subset=[market]).month
            if len(months) != (cut - months.min()).n + 1:
                raise RefreshError(f"{item} {market}: 중간에 빈 달이 있습니다")


def latest_cut(panel: pd.DataFrame, today: date, items: tuple[str, ...] = fc.ITEMS) -> pd.Period:
    """품목마다 도매가와 소매가(마늘은 통마늘 도매가도)가 모두 나온 마지막 달. 끝나지 않은 이번 달은 쓰지 않는다."""
    done = panel[panel.month < pd.Period(today, freq="M")]
    return min(
        done[done["item"] == item].dropna(subset=[market]).month.max()
        for item in items for market in fc.markets_of(panel, item)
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


def check_against_published(panel: pd.DataFrame, cut: pd.Period, history: Path,
                            items: tuple[str, ...] = fc.ITEMS, markets: tuple[str, ...] = fc.MARKETS) -> None:
    """이미 공개한 지난 가격과 비교해 잘못 받은 자료가 웹에 나가지 않게 한다."""
    old = pd.read_csv(history)
    old["month"] = pd.PeriodIndex(old.month, freq="M")
    if cut < old.month.max():
        raise RefreshError(f"받은 가격이 {cut}까지라 공개된 {old.month.max()}보다 오래됐습니다")
    if fc.BULB in old and fc.BULB not in panel:
        raise RefreshError("통마늘 가격을 받지 못했습니다")
    merged = old.merge(panel, on=["item", "month"], how="left", suffixes=("_old", ""))
    for market in (*markets, *([fc.BULB] if fc.BULB in old else [])):
        published = merged[merged[f"{market}_old"].notna()]
        change = (published[market] / published[f"{market}_old"] - 1).abs()
        bad = published[~(change <= MAX_REVISION)]  # 빈칸도 걸린다
        if len(bad):
            row = bad.iloc[0]
            raise RefreshError(
                f"공개된 가격과 크게 다릅니다: {row['item']} {row.month} {market} "
                f"{row[f'{market}_old']} → {row[market]} (모두 {len(bad)}건)")
    for item in items:
        prices = panel[(panel["item"] == item) & (panel.month <= cut)].set_index("month")
        for market in fc.markets_of(panel, item) if markets == fc.MARKETS else markets:
            ratio = (prices[market] / prices[market].shift())[prices.index > old.month.max()]
            if ((ratio > MAX_JUMP) | (ratio < 1 / MAX_JUMP)).any():
                raise RefreshError(f"{item} {market} 가격이 한 달 사이 {MAX_JUMP:.0f}배 넘게 움직였습니다")
