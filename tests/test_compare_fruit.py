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
    f = cf.Fruit(data_dir, "apple", "auction")
    assert f.production(2020, ym(2020, 12)) == 400.0  # 이듬해 1월 예측부터 통계
    assert f.production(2020, ym(2020, 11)) == 312.0  # 12월 초에는 12월호 전망
    assert f.production(2020, ym(2020, 7)) == 308.0
    assert f.production(2020, ym(2020, 4)) == pytest.approx(420.0)  # 최근 5년 평균 단수


def test_predict_ignores_later_prices(data_dir):
    f = cf.Fruit(data_dir, "apple", "auction")
    before = f.predict(2024, ym(2023, 11))
    f.prices[f.prices.index > ym(2023, 11)] += 1
    after = f.predict(2024, ym(2023, 11))
    pd.testing.assert_frame_equal(before[list(cf.METHODS)], after[list(cf.METHODS)])
    assert 7 not in set(before.month.dt.month)  # 가격이 없는 달은 예측하지 않는다


def test_at_prices_follow_the_variety_of_the_month(tmp_path):
    folder = tmp_path / "raw" / "monthly_price" / "apple"
    folder.mkdir(parents=True)
    rows = [(ym_, v, se, unit, price) for ym_ in ("202408", "202409", "202411") for v, price in
            (("쓰가루(아오리)", 100), ("홍로", 200), ("후지", 300)) for se, unit in (("중도매", "kg"), ("소매", "개"))]
    pd.DataFrame([{"exmn_ym": m, "vrty_nm": v, "se_nm": se, "unit": u, "unit_sz": "10", "grd_nm": "상품",
                   "sgg_cd": "1101", "pmm_avgprc": str(p * (1 if u == "kg" else 2))} for m, v, se, u, p in rows]
                 ).to_json(folder / "a.jsonl", orient="records", lines=True)
    assert cf.load_prices(tmp_path, "apple", "wholesale").tolist() == [10, 20, 30]
    assert cf.load_prices(tmp_path, "apple", "retail").tolist() == [20, 40, 60]
