import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("numpy")
from farmprice.model.panel import add_bulb, bulb_prices  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "compare_garlic_bulb", Path(__file__).parents[1] / "scripts" / "compare_garlic_bulb.py")
bulb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bulb)


def test_filled_and_chart_months_are_not_scored(tmp_path):
    path = tmp_path / "p.csv"
    pd.DataFrame({"kind": ["month"] * 4 + ["crop_year"], "month": ["2020-05", "2020-06", "2020-07", "2020-08", None],
                  "krw_per_kg": [1, 2, 3, 4, 9], "method": ["filled", "reported", "derived", "chart", "reported"],
                  }).to_csv(path, index=False)
    prices, scored = bulb.reported_prices(path)
    assert prices.tolist() == [1, 2, 3, 4] and scored.tolist() == [2, 3]


def _row(**kw):
    return {"exmn_ym": "202401", "se_nm": "중도매", "grd_nm": "상품", "unit": "kg", "unit_sz": "10",
            "vrty_nm": "난지", "sgg_cd": "1101", "pmm_avgprc": "50000", **kw}


def test_bulb_prices_keep_only_warm_type_top_grade_wholesale():
    raw = pd.DataFrame([_row(), _row(sgg_cd="2100", pmm_avgprc="60000"),
                        _row(vrty_nm="난지(남도)", pmm_avgprc="80000"),
                        _row(vrty_nm="한지", pmm_avgprc="90000"),
                        _row(grd_nm="중품", pmm_avgprc="10000"),
                        _row(se_nm="소매", pmm_avgprc="99000")])
    assert bulb_prices(raw).tolist() == [5500.0]


def test_bulb_prices_refuse_unknown_varieties():
    with pytest.raises(ValueError, match="한지"):
        bulb_prices(pd.DataFrame([_row(vrty_nm="한지")]))


def test_storage_takes_off_the_weight_lost_in_store():
    prices = pd.Series([1000.0, 1000.0], pd.PeriodIndex(["2020-07", "2021-02"], freq="M"))
    assert bulb.storage(prices).gain_pct.tolist() == [-13.0]


def test_months_without_a_survey_carry_the_last_price_for_half_a_year():
    months = pd.period_range("2024-01", periods=9, freq="M")
    out = add_bulb(pd.DataFrame({"wholesale": 1.0}, index=months), pd.Series([500.0], months[:1]))
    assert out.bulb.notna().tolist() == [True] * 7 + [False] * 2
    assert out.bulb_carried.tolist() == [False] + [True] * 6 + [False] * 2
