import numpy as np
import pandas as pd
import pytest

from farmprice.model import fruit as fr
from farmprice.model.forecast import ym


@pytest.fixture
def fruit():
    rng = np.random.default_rng(0)
    months = [m for m in pd.period_range("2004-01", "2026-11", freq="M") if m.month != 7]
    prices = pd.Series(3000 + 200 * rng.standard_normal(len(months)), index=pd.PeriodIndex(months))
    years = range(2005, 2028)
    supply = pd.DataFrame({"area_ha": 30000.0, "planned_area_ha": 30000.0,
                           "production_kt": [400.0 + 10 * (y % 5) for y in years]}, index=years)
    for m in range(7, 13):
        supply[f"est_{m}_kt"] = 300.0 + m
    return fr.Fruit(prices, supply, "apple")


def test_production_uses_only_what_was_published(fruit):
    f = fruit
    assert f.production(2020, ym(2020, 12)) == 400.0  # 이듬해 1월 예측부터 통계
    assert f.production(2020, ym(2020, 11)) == 312.0  # 12월 초에는 12월호 전망
    assert f.production(2020, ym(2020, 7)) == 308.0
    assert f.production(2020, ym(2020, 4)) == pytest.approx(420.0)  # 최근 5년 평균 단수


def test_predict_ignores_later_prices(fruit):
    f = fruit
    before = f.predict(2024, ym(2023, 11))
    f.prices[f.prices.index > ym(2023, 11)] += 1
    after = f.predict(2024, ym(2023, 11))
    pd.testing.assert_frame_equal(before[list(fr.METHODS)], after[list(fr.METHODS)])
    assert 7 not in set(before.month.dt.month)  # 가격이 없는 달은 예측하지 않는다


def test_at_prices_follow_the_variety_of_the_month(tmp_path):
    folder = tmp_path / "raw" / "monthly_price" / "apple"
    folder.mkdir(parents=True)
    rows = [(ym_, v, se, unit, price) for ym_ in ("202408", "202409", "202411") for v, price in
            (("쓰가루(아오리)", 100), ("홍로", 200), ("후지", 300)) for se, unit in (("중도매", "kg"), ("소매", "개"))]
    pd.DataFrame([{"exmn_ym": m, "vrty_nm": v, "se_nm": se, "unit": u, "unit_sz": "10", "grd_nm": "상품",
                   "sgg_cd": "1101", "pmm_avgprc": str(p * (1 if u == "kg" else 2))} for m, v, se, u, p in rows]
                 ).to_json(folder / "a.jsonl", orient="records", lines=True)
    assert fr.load_prices(tmp_path, "apple", "wholesale").tolist() == [10, 20, 30]
    assert fr.load_prices(tmp_path, "apple", "retail").tolist() == [20, 40, 60]


def test_apple_uses_the_season_only_from_november(fruit):
    methods = ("current", "season_full", "onion_rule", "first_season")
    november, december = (fruit.predict(2024, cut, methods) for cut in (ym(2023, 11), ym(2023, 12)))
    stored = november[november.stored]
    assert (stored.first_season == stored.season_full).all() and (stored.first_season != stored.current).any()
    fresh = november[~november.stored]
    assert (fresh.first_season == fresh.onion_rule).all()
    assert (december.first_season == december.onion_rule).all()


def test_web_tables_use_the_chosen_method(fruit):
    cut = ym(2023, 11)
    table = fr.web_tables(fruit, 2024, cut)["fruit_forecast"]
    chosen = fruit.predict(2024, cut, (fr.METHOD["apple"],))
    assert table.mid.to_numpy() == pytest.approx(np.exp(chosen[fr.METHOD["apple"]]).to_numpy(), abs=5.01)
