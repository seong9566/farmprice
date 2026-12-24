import numpy as np
import pandas as pd
import pytest

from farmprice.cli import main
from farmprice.model import forecast as fc
from farmprice.model.panel import krei_december, monthly_imports, monthly_prices


def _price_row(ym, city, price, variety="양파", se="중도매", size="15", grade="상품"):
    return {"exmn_ym": ym, "sgg_cd": city, "pmm_avgprc": str(price), "unit": "kg",
            "unit_sz": size, "se_nm": se, "vrty_nm": variety, "grd_nm": grade}


def test_monthly_prices_converts_to_kg_and_skips_late_cities():
    rows = []
    for m in range(1, 13):
        rows += [_price_row(f"2024{m:02d}", "1101", 15000), _price_row(f"2024{m:02d}", "2100", 30000)]
    rows.append(_price_row("202412", "9999", 900000))  # 한 달만 조사된 도시
    rows.append(_price_row("202412", "1101", 900000, variety="수입"))
    out = monthly_prices(pd.DataFrame(rows), "onion")
    assert set(out.wholesale) == {1500.0}


def test_garlic_uses_old_variety_only_while_it_exists():
    rows = [
        _price_row("201801", "1101", 120000, "깐마늘(국산)", size="20"),
        _price_row("201801", "1101", 200000, "깐마늘(대서)", size="20"),
        _price_row("201802", "1101", 140000, "깐마늘(대서)", size="20"),
        _price_row("201802", "1101", 999000, "깐마늘(남도)", size="20"),
    ]
    assert monthly_prices(pd.DataFrame(rows), "garlic").wholesale.tolist() == [6000.0, 7000.0]


def test_monthly_imports_leaves_price_blank_without_volume():
    raw = pd.DataFrame([
        {"year": "2024.01", "hsCd": "0703101000", "impWgt": "2000", "impDlr": "1000"},
        {"year": "2024.02", "hsCd": "0703101000", "impWgt": "0", "impDlr": "0"},
    ])
    out = monthly_imports(raw)
    assert out.import_fresh_t.tolist() == [2.0, 0.0]
    assert out.import_fresh_usd_kg.iloc[0] == 0.5 and np.isnan(out.import_fresh_usd_kg.iloc[1])


ELASTICITY = -2.0


@pytest.fixture
def panel():
    """가격이 '평년 생산량 대비 차이 × 탄력성'으로만 움직이는 가짜 자료."""
    rng = np.random.default_rng(0)
    frames = []
    for item in fc.ITEMS:
        gap = pd.Series(rng.normal(0, 0.1, 17), index=range(2010, 2027))
        gap[2010:2014] = 0.0
        production = pd.Series(1000.0, index=gap.index)
        price = pd.Series(100.0, index=gap.index)
        for y in range(2015, 2027):
            window = range(y - 5, y)
            production[y] = np.exp(np.log(production[list(window)]).mean() + gap[y])
            price[y] = np.exp(np.log(price[list(window)]).mean() + ELASTICITY * gap[y])
        for y in gap.index:
            for m in range(1, 13):
                frames.append({"item": item, "month": pd.Period(year=y, month=m, freq="M"),
                               "year": y, "area_ha": 100.0, "production_t": production[y],
                               "wholesale": price[y], "retail": price[y] * 2})
    df = pd.DataFrame(frames)
    return df[df.month <= pd.Period("2026-11")]


def test_elasticity_is_recovered(panel):
    model = fc.CropModel(panel, "onion", "wholesale")
    assert model.elasticity(model.prices, "main", 2027) == pytest.approx(ELASTICITY)


@pytest.mark.parametrize("item", ["onion", "garlic"])
@pytest.mark.parametrize("cut", ["2023-11", "2024-02", "2024-05", "2024-07", "2024-11"])
def test_prediction_ignores_the_future(panel, item, cut):
    cut = pd.Period(cut, freq="M")
    changed = panel.copy()
    changed.loc[changed.month > cut, ["wholesale", "retail"]] *= 50
    # 그해 생산량은 7월 말에 발표되므로 7월 가격까지 아는 예측부터만 쓸 수 있다
    hidden = changed.year >= (2025 if cut >= pd.Period("2024-07") else 2024)
    changed.loc[hidden, "production_t"] *= 50
    a, b = (fc.CropModel(p, item, "wholesale").predict(2024, cut) for p in (panel, changed))
    pd.testing.assert_frame_equal(a, b)


def test_current_price_gap_fades_month_by_month(panel):
    raised = panel.copy()
    raised.loc[raised.month == pd.Period("2024-06"), "wholesale"] *= 1.5
    a, b = (fc.CropModel(p, "onion", "wholesale").predict(2024, pd.Period("2024-06"))
            for p in (panel, raised))
    lift = (b.log_price - a.log_price).to_numpy()
    assert lift[:3] == pytest.approx(np.log(1.5) * 0.8 ** np.arange(1, 4))


def test_cut_outside_the_crop_year_is_rejected():
    with pytest.raises(ValueError):
        fc.check_cut(2027, pd.Period("2026-10", freq="M"))


def test_forecast_covers_december_to_december_with_ordered_range(panel):
    out = fc.forecast(panel, 2027, fc.backtest(panel, 2026))
    onion = out[(out["item"] == "onion") & (out.market == "wholesale")]
    assert [str(onion.month.iloc[0]), str(onion.month.iloc[-1]), len(onion)] == ["2026-12", "2027-12", 13]
    assert ((out.low <= out.mid) & (out.mid <= out.high)).all()


def test_missing_outlook_is_an_error_not_a_guess(panel):
    with pytest.raises(ValueError):
        fc.CropModel(panel, "onion", "wholesale").predict(2028, pd.Period("2026-11", freq="M"))


def test_krei_table_has_one_row_per_item_and_year():
    krei = krei_december()
    assert not krei.duplicated(["item", "target_year"]).any()
    assert set(krei[krei.area_ha.notna()].groupby("item").target_year.max()) == {2027}


def test_forecast_command_reports_missing_raw_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FARMPRICE_DATA_DIR", str(tmp_path))
    assert main(["forecast", "--year", "2027"]) == 1
    assert "원본이 없습니다" in capsys.readouterr().err
    assert not (tmp_path / "processed").exists()


def test_running_month_replaces_only_the_first_month(panel):
    tested = fc.backtest(panel, 2026)
    plain = fc.forecast(panel, 2027, tested)
    out = fc.forecast(panel, 2027, tested, running={("onion", "wholesale"): np.log(1234.0)})
    changed = (out["item"] == "onion") & (out.market == "wholesale") & (out.month == out.month.min())
    assert out.mid[changed].tolist() == [1230]
    assert out.mid[~changed].tolist() == plain.mid[~changed].tolist()
    assert ((out.low <= out.mid) & (out.mid <= out.high)).all()
