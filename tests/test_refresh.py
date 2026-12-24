from datetime import date

import numpy as np
import pandas as pd
import pytest

from farmprice import cli, refresh
from farmprice.collectors.base import CollectResult
from farmprice.model import forecast as fc
from farmprice.model import fruit as fr


def _panel(last="2026-11", production_until=2026):
    frames = []
    for item in fc.ITEMS:
        months = pd.period_range("2010-01", last, freq="M")
        frames.append(pd.DataFrame({
            "item": item, "month": months, "year": months.year, "area_ha": 100.0,
            "production_t": np.where(months.year <= production_until, 1000.0, np.nan),
            "wholesale": 1000.0, "retail": 2000.0, "import_fresh_t": 10.0}))
    return pd.concat(frames, ignore_index=True)


def ym(text):
    return pd.Period(text, freq="M")


def test_latest_cut_waits_for_every_price_and_skips_the_running_month():
    panel = _panel("2026-12")
    assert refresh.latest_cut(panel, date(2026, 12, 22)) == ym("2026-11")
    panel.loc[(panel["item"] == "garlic") & (panel.month == ym("2026-11")), "retail"] = np.nan
    assert refresh.latest_cut(panel, date(2026, 12, 22)) == ym("2026-10")


@pytest.mark.parametrize("cut, year", [("2026-10", 2026), ("2026-11", 2027), ("2026-12", 2027), ("2027-06", 2027)])
def test_year_moves_on_with_november_prices(cut, year):
    assert refresh.choose_year(_panel(cut), ym(cut)) == year


def test_keeps_the_old_year_until_the_december_outlook_is_filled():
    panel = _panel("2027-12", production_until=2027)
    assert refresh.choose_year(panel, ym("2027-11")) == 2027
    with pytest.raises(refresh.RefreshError, match="재배면적"):
        refresh.choose_year(panel, ym("2027-12"))


def test_stops_after_july_without_the_real_harvest():
    with pytest.raises(refresh.RefreshError, match="생산량"):
        refresh.choose_year(_panel("2027-07"), ym("2027-07"))


def _history(tmp_path, wholesale=1000.0):
    path = tmp_path / "history.csv"
    path.write_text(f"month,item,wholesale,retail\n2026-10,onion,{wholesale},2000.0\n2026-10,garlic,1000,2000\n")
    return path


def test_published_prices_guard(tmp_path):
    panel = _panel()
    refresh.check_against_published(panel, ym("2026-11"), _history(tmp_path, 1050))
    with pytest.raises(refresh.RefreshError, match="크게 다릅니다"):
        refresh.check_against_published(panel, ym("2026-11"), _history(tmp_path, 1500))
    with pytest.raises(refresh.RefreshError, match="오래됐습니다"):
        refresh.check_against_published(panel, ym("2026-09"), _history(tmp_path))
    panel.loc[panel.month == ym("2026-11"), "wholesale"] = 9000
    with pytest.raises(refresh.RefreshError, match="3배"):
        refresh.check_against_published(panel, ym("2026-11"), _history(tmp_path))


def test_import_reason_uses_the_last_published_month():
    panel = _panel()
    panel.loc[panel.month == ym("2026-10"), "import_fresh_t"] = 25.0
    panel.loc[panel.month == ym("2026-11"), "import_fresh_t"] = np.nan
    out = fc.reasons(panel, 2027).set_index(["item", "reason"]).change_pct
    assert out["onion", "최근 3개월 수입량(최근 5년 같은 때 대비)"] == 50.0


def test_collect_failure_never_prints_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FARMPRICE_DATA_DIR", str(tmp_path / "data"))

    def broken(self, item, start, end):
        raise OSError("https://example.test?serviceKey=SECRET")

    monkeypatch.setattr(cli.COLLECTORS["monthly_price"], "collect", broken)
    assert cli.main(["refresh", "--published", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "수집 실패: OSError" in err and "SECRET" not in err


def test_collect_ranges_end_with_last_month(tmp_path, monkeypatch):
    calls = {}

    def fake(self, item, start, end):
        calls[self.source] = (start, end)
        return CollectResult(self.source, item.key, [{"a": 1}], [])

    for source in ("monthly_price", "customs_trade", "kosis_area", "retail_price", "region_price"):
        monkeypatch.setattr(cli.COLLECTORS[source], "collect", fake)
    settings = cli.Settings(None, None, None, None, tmp_path)
    refresh.collect_all(settings, date(2027, 1, 5))
    assert calls == {
        "monthly_price": (date(2010, 1, 1), date(2026, 12, 31)),
        "customs_trade": (date(2020, 1, 1), date(2026, 12, 31)),
        "kosis_area": (date(2010, 1, 1), date(2026, 12, 31)),
        "retail_price": (date(2026, 11, 1), date(2027, 1, 5)),
        "region_price": (date(2026, 11, 1), date(2027, 1, 5)),
    }


def _fake_livestock(monkeypatch, skip=()):
    """달마다 한 행을 돌려주고, 받은 해를 기록한다."""
    calls = []

    def fake(self, item, start, end):
        calls.append((self.source, item.key, start.year))
        field = refresh.LIVESTOCK_MONTH[self.source]
        months = [m.strftime("%Y%m") for m in pd.period_range(start, end, freq="M")]
        rows = [{field: m} for m in months if m not in skip]
        return CollectResult(self.source, item.key, rows, [])

    for source in refresh.LIVESTOCK_STARTS:
        monkeypatch.setattr(cli.COLLECTORS[source], "collect", fake)
    return calls


def test_livestock_reuses_old_years_and_refetches_the_last_two(tmp_path, monkeypatch):
    calls = _fake_livestock(monkeypatch)
    settings = cli.Settings(None, None, None, None, tmp_path)
    refresh.collect_livestock(settings, date(2027, 1, 5))
    assert min(y for s, _, y in calls if s == "ekape_auction_month") == 2005
    calls.clear()
    refresh.collect_livestock(settings, date(2027, 1, 6))
    assert sorted({y for *_, y in calls}) == [2025, 2026]


def test_livestock_allows_only_the_last_month_to_be_missing(tmp_path, monkeypatch):
    settings = cli.Settings(None, None, None, None, tmp_path)
    _fake_livestock(monkeypatch, skip=("202612",))
    refresh.collect_livestock(settings, date(2027, 1, 5))
    _fake_livestock(monkeypatch, skip=("202611",))
    with pytest.raises(refresh.RefreshError, match="2026-11"):
        refresh.collect_livestock(settings, date(2027, 1, 5))


def test_livestock_stops_on_a_gap():
    panel = pd.concat([pd.DataFrame({"item": item, "month": pd.period_range("2020-01", "2026-11", freq="M"),
                                     "wholesale": 5000.0, "retail": 2500.0}) for item in ("beef", "pork")],
                      ignore_index=True)
    refresh.check_no_gap(panel, ym("2026-11"))
    panel.loc[(panel["item"] == "pork") & (panel.month == ym("2023-05")), "retail"] = np.nan
    with pytest.raises(refresh.RefreshError, match="빈 달"):
        refresh.check_no_gap(panel, ym("2026-11"))


def test_whole_garlic_is_forecast_checked_and_required_once_published(tmp_path):
    panel = _panel()
    panel["bulb"] = np.where(panel["item"] == "garlic", 500.0, np.nan)
    assert fc.markets_of(panel, "garlic")[-1] == "bulb" and "bulb" not in fc.markets_of(panel, "onion")
    history = tmp_path / "history.csv"
    history.write_text("month,item,wholesale,retail,bulb\n2026-10,onion,1000,2000,\n2026-10,garlic,1000,2000,500\n")
    refresh.check_against_published(panel, ym("2026-11"), history)
    with pytest.raises(refresh.RefreshError, match="통마늘"):
        refresh.check_against_published(panel.drop(columns="bulb"), ym("2026-11"), history)
    late = (panel["item"] == "garlic") & (panel.month == ym("2026-11"))
    panel.loc[late, "bulb"] = np.nan
    assert refresh.latest_cut(panel, date(2026, 12, 22)) == ym("2026-10")
    panel.loc[(panel["item"] == "garlic") & (panel.month == ym("2026-10")), "bulb"] = 700.0
    with pytest.raises(refresh.RefreshError, match="bulb"):
        refresh.check_against_published(panel, ym("2026-10"), history)


def test_whole_garlic_gets_its_own_forecast_rows():
    panel = _panel("2026-11")
    panel["bulb"] = np.where(panel["item"] == "garlic", 500.0, np.nan)
    tested = fc.backtest(panel, 2026, ym("2026-11"))
    out = fc.forecast(panel, 2027, tested, ym("2026-11"))
    assert set(out[out.market == "bulb"]["item"]) == {"garlic"}
    assert out[out.market == "bulb"].mid.tolist() == pytest.approx([500] * 13, abs=60)


def test_carried_whole_garlic_months_are_not_scored():
    panel = _panel("2026-11")
    garlic = panel["item"] == "garlic"
    panel["bulb"] = np.where(garlic, 500.0, np.nan)
    panel["bulb_carried"] = pd.Series(np.where(garlic, panel.month == ym("2025-03"), None))
    tested = fc.backtest(panel, 2026, ym("2026-11"))
    months = tested[(tested.market == "bulb") & (tested.target_year == 2025)].month
    assert ym("2025-03") not in set(months) and ym("2025-04") in set(months)


def _fruits(last="2026-11", planned_until=2027):
    months = pd.period_range("2010-01", last, freq="M")
    supply = pd.DataFrame({"planned_area_ha": 100.0}, index=range(2005, planned_until + 1))
    return {i: fr.Fruit(pd.Series(1000.0, index=months), supply, i) for i in fr.ITEMS}


def test_fruit_cut_waits_for_both_and_stops_on_a_gap():
    fruits = _fruits("2026-12")
    assert refresh.fruit_cut(fruits, date(2026, 12, 22)) == ym("2026-11")
    fruits["pear"].prices = fruits["pear"].prices[:ym("2026-10")]
    assert refresh.fruit_cut(fruits, date(2026, 12, 22)) == ym("2026-10")
    fruits["apple"].prices = fruits["apple"].prices.drop(ym("2026-08"))
    with pytest.raises(refresh.RefreshError, match="2026-08"):
        refresh.fruit_cut(fruits, date(2026, 12, 22))


def test_fruit_year_needs_the_next_planned_area():
    assert refresh.fruit_year(_fruits(), ym("2026-10")) == 2026
    assert refresh.fruit_year(_fruits(), ym("2026-11")) == 2027
    assert refresh.fruit_year(_fruits(), ym("2027-11")) == 2027
    with pytest.raises(refresh.RefreshError, match="재배면적"):
        refresh.fruit_year(_fruits(), ym("2027-12"))


def test_published_fruit_prices_guard(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("month,item,variety,wholesale\n2026-10,apple,홍로,1000\n2026-10,pear,신고,1000\n")
    months = pd.period_range("2026-10", "2026-11", freq="M")
    panel = pd.concat([pd.DataFrame({"item": i, "month": months, "wholesale": 1050}) for i in fr.ITEMS])
    refresh.check_against_published(panel, ym("2026-11"), path, fr.ITEMS, ("wholesale",))
    with pytest.raises(refresh.RefreshError, match="크게 다릅니다"):
        refresh.check_against_published(panel.assign(wholesale=1500), ym("2026-11"), path, fr.ITEMS, ("wholesale",))


def test_fruit_daily_prices_are_collected_for_both_from_last_month(tmp_path, monkeypatch):
    calls = []

    def fake(self, item, start, end):
        calls.append((self.source, item.key, start, end))
        return CollectResult(self.source, item.key, [{"a": 1}], [])

    for source in (*refresh.FRUIT_STARTS, "region_price"):
        monkeypatch.setattr(cli.COLLECTORS[source], "collect", fake)
    refresh.collect_fruit(cli.Settings(None, None, None, None, tmp_path), date(2027, 1, 5))
    daily = [call[1:] for call in calls if call[0] == "region_price"]
    # 배는 매주 다시 예측하지 않아도 이번 달 평균에 쓴다. 월 가격이 늦으면 지난달이 기준일의 달이다.
    assert daily == [(item, date(2026, 12, 1), date(2027, 1, 5)) for item in fr.ITEMS]


def test_fruit_collectors_accept_the_items_they_are_asked_for(tmp_path):
    settings = cli.Settings("key", "key", "key", "key", tmp_path)
    for source in (*refresh.FRUIT_STARTS, "region_price"):
        for item in fr.ITEMS:
            reqs = cli.COLLECTORS[source](settings).plan(refresh.get_item(item), date(2025, 1, 1), date(2026, 11, 30))
            assert reqs, (source, item)
