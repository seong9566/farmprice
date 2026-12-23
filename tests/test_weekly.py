from datetime import date

import numpy as np
import pandas as pd
import pytest

from farmprice.model import forecast as fc
from farmprice.model import weekly


def ym(text):
    return pd.Period(text, freq="M")


def _raw(prices):
    """(날짜, 지역, 100g 가격) 목록을 소매가 원본 모양으로 만든다."""
    return pd.DataFrame([{
        "se_nm": "소매", "vrty_nm": "양파", "grd_nm": "상품", "sgg_cd": city, "exmn_ymd": day,
        "exmn_dd_prc": str(price), "unit_sz": "1"} for day, city, price in prices])


@pytest.mark.parametrize("today, on", [
    (date(2026, 12, 8), None),  # 8일 가격은 9일부터 쓴다
    (date(2026, 12, 9), 8), (date(2026, 12, 22), 15), (date(2026, 12, 31), 28),
    (date(2027, 1, 3), 28),  # 12월 가격이 아직 없으면 12월 마지막 주를 쓴다
    (date(2026, 11, 30), None),
])
def test_only_finished_weeks_after_the_last_month(today, on):
    assert weekly.usable_day(ym("2026-11"), today) == on


def test_move_compares_the_same_city():
    raw = _raw([("20261110", "A", 100), ("20261110", "B", 1000),
                ("20261212", "A", 110), ("20261205", "A", 500), ("20261216", "A", 500)])
    on, move = weekly.latest_move(weekly.daily_retail(raw), ym("2026-11"), date(2026, 12, 16))
    assert on == 15 and move == pytest.approx(np.log(1.1))


def test_no_survey_in_the_week_means_no_change():
    raw = _raw([("20261110", "A", 100), ("20261202", "A", 110)])
    assert weekly.latest_move(weekly.daily_retail(raw), ym("2026-11"), date(2026, 12, 16)) is None


def test_wholesale_uses_the_monthly_variety_and_grade():
    rows = [("20261110", "상품", "깐마늘(대서)", 9000), ("20261212", "상품", "깐마늘(대서)", 9900),
            ("20261212", "중품", "깐마늘(대서)", 1), ("20261212", "상품", "깐마늘(남도)", 1)]
    raw = pd.DataFrame([{"se_nm": "중도매", "vrty_nm": variety, "grd_nm": grade, "sgg_cd": "1101", "unit": "kg",
                         "unit_sz": "1", "exmn_ymd": day, "exmn_dd_avg_prc": str(price)}
                        for day, grade, variety, price in rows])
    on, move = weekly.latest_move(weekly.daily_prices(raw, "garlic", "wholesale"), ym("2026-11"), date(2026, 12, 16))
    assert on == 15 and move == pytest.approx(np.log(1.1))


def _predicted(seasons, supply=0.0):
    n = len(seasons)
    return pd.DataFrame({"h": range(1, n + 1), "season": seasons, "supply_only": supply})


def test_restart_fades_the_new_gap_from_the_running_month():
    out = fc.restart(_predicted(["main"] * 3), "onion", ym("2027-06"), 1.0)
    assert out.tolist() == pytest.approx([1.0, 0.8, 0.64])


def test_restart_keeps_the_price_for_old_stock_and_harvested_garlic():
    out = fc.restart(_predicted(["old", "old", "early"]), "onion", ym("2027-01"), 1.0)
    assert out.tolist() == pytest.approx([1.0, 1.0, 0.64])
    assert (fc.restart(_predicted(["main", "main", "next"]), "garlic", ym("2027-08"), 1.0) == 1.0).all()
    # 전년 11월은 아직 수확 전이라 햇마늘은 계산값 쪽으로 간다
    assert fc.restart(_predicted(["old", "main"]), "garlic", ym("2026-11"), 1.0)[1] == pytest.approx(0.9)


def test_restart_with_an_unchanged_calculated_price_matches_predict():
    months = pd.period_range("2010-01", "2026-11", freq="M")
    panel = pd.DataFrame({"item": "onion", "month": months, "year": months.year, "area_ha": 100.0,
                          "production_t": 1000.0, "retail": 1000.0})
    df = fc.CropModel(panel, "onion", "retail").predict(2026, ym("2026-05"), gap=0.0)
    out = fc.restart(df, "onion", ym("2026-05"), df.log_price.iloc[0])
    assert out.tolist() == pytest.approx(df.log_price.tolist())


@pytest.mark.parametrize("item, market, near", [("garlic", "wholesale", 2), ("garlic", "bulb", 0),
                                                ("garlic", "retail", 0), ("onion", "wholesale", 0)])
def test_only_peeled_garlic_wholesale_keeps_the_current_price_for_two_months(item, market, near):
    df = pd.DataFrame({"item": item, "market": market, "h": [1, 2, 3]})
    out = fc.keep_near(df, pd.Series([0.1, 0.2, 0.3]), 1.0)
    assert out.tolist() == [1.0 if h <= near else h / 10 for h in (1, 2, 3)]


def _garlic_panel():
    months = pd.period_range("2010-01", "2027-05", freq="M")
    return pd.DataFrame({"item": "garlic", "month": months, "year": months.year, "area_ha": 100.0,
                         "production_t": 1000.0, "wholesale": 1000.0 + 50 * months.month, "retail": 1000.0,
                         "bulb": 500.0})


def test_forecast_uses_the_recent_price_for_this_and_next_month(monkeypatch):
    monkeypatch.setattr(fc, "ITEMS", ("garlic",))
    panel, cut = _garlic_panel(), ym("2027-05")
    tested = fc.backtest(panel, 2026, cut)
    for moves, now in ((None, 1250), ({("garlic", "wholesale"): np.log(1.2)}, 1500)):
        out = fc.forecast(panel, 2027, tested, cut, moves)
        mid = out[out.market == "wholesale"].mid.tolist()
        assert mid[:2] == [now, now] and mid[2] != now
