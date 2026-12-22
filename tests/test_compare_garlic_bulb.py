import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("numpy")
spec = importlib.util.spec_from_file_location(
    "compare_garlic_bulb", Path(__file__).parents[1] / "scripts" / "compare_garlic_bulb.py")
bulb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bulb)


def test_only_months_before_the_monthly_series_are_filled():
    monthly = pd.Series([100.0, 120.0], pd.PeriodIndex(["2020-06", "2020-08"], freq="M"))
    yearly = pd.Series({2019: 50.0, 2020: 999.0})
    months = pd.period_range("2020-05", "2020-08", freq="M")
    out = bulb.fill_with_crop_year(monthly, yearly, months)
    assert out["2020-05"] == 50 and out["2020-06"] == 100 and out["2020-08"] == 120
    assert pd.isna(out["2020-07"])


def _row(**kw):
    return {"exmn_ym": "202401", "se_nm": "중도매", "grd_nm": "상품", "unit": "kg", "unit_sz": "10",
            "vrty_nm": "난지", "sgg_cd": "1101", "pmm_avgprc": "50000", **kw}


def test_api_prices_keep_only_warm_type_top_grade_wholesale():
    raw = pd.DataFrame([_row(), _row(sgg_cd="2100", pmm_avgprc="60000"),
                        _row(vrty_nm="한지", pmm_avgprc="90000"),
                        _row(grd_nm="중품", pmm_avgprc="10000"),
                        _row(se_nm="소매", pmm_avgprc="99000")])
    assert bulb.api_prices(raw).tolist() == [5500.0]


def test_api_prices_refuse_unknown_varieties():
    with pytest.raises(ValueError, match="한지"):
        bulb.api_prices(pd.DataFrame([_row(vrty_nm="한지")]))
