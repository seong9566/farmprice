import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import compare_fruit as cf  # noqa: E402

from farmprice.model.forecast import ym  # noqa: E402


@pytest.fixture
def data_dir(tmp_path):
    events = tmp_path / "events"
    events.mkdir()
    rng = np.random.default_rng(0)
    months = [m for m in pd.period_range("2004-01", "2026-11", freq="M") if m.month != 7]
    pd.DataFrame({"item": "apple", "month": [str(m) for m in months],
                  "krw_per_kg": 3000 + 200 * rng.standard_normal(len(months))}).to_csv(events / "fruit_price.csv", index=False)
    years = range(2005, 2028)
    supply = pd.DataFrame({"item": "apple", "year": years, "area_ha": 30000.0, "planned_area_ha": 30000.0,
                           "production_kt": [400.0 + 10 * (y % 5) for y in years]})
    for m in range(7, 13):
        supply[f"est_{m}_kt"] = 300.0 + m
    supply.to_csv(events / "fruit_supply.csv", index=False)
    return tmp_path


def test_production_uses_only_what_was_published(data_dir):
    f = cf.Fruit(data_dir, "apple")
    assert f.production(2020, ym(2020, 12)) == 400.0  # 이듬해 1월 예측부터 통계
    assert f.production(2020, ym(2020, 11)) == 312.0  # 12월 초에는 12월호 전망
    assert f.production(2020, ym(2020, 7)) == 308.0
    assert f.production(2020, ym(2020, 4)) == pytest.approx(420.0)  # 최근 5년 평균 단수


def test_predict_ignores_later_prices(data_dir):
    f = cf.Fruit(data_dir, "apple")
    before = f.predict(2024, ym(2023, 11))
    f.prices[f.prices.index > ym(2023, 11)] += 1
    after = f.predict(2024, ym(2023, 11))
    pd.testing.assert_frame_equal(before[list(cf.METHODS)], after[list(cf.METHODS)])
    assert 7 not in set(before.month.dt.month)  # 가격이 없는 달은 예측하지 않는다
