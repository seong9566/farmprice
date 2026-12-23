import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "research"))
import common  # noqa: E402
import crops  # noqa: E402
import ledger  # noqa: E402
import round2  # noqa: E402
import round3  # noqa: E402

from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model.forecast import ym  # noqa: E402


@pytest.fixture
def pear():
    """Crop을 파일 없이 만든다."""
    rng = np.random.default_rng(0)
    months = pd.period_range("2004-01", "2026-11", freq="M")
    years = range(2005, 2028)
    supply = pd.DataFrame({"area_ha": 9000.0, "planned_area_ha": 9000.0,
                           "production_kt": [200.0 + 9 * (y % 5) for y in years]}, index=years)
    for m in range(7, 13):
        supply[f"est_{m}_kt"] = 190.0 + m
    c = crops.Crop.__new__(crops.Crop)
    c.item, c.is_fruit, c.old_last, c.carry = "pear", True, fr.OLD_LAST, 0.8
    c.model = fr.Fruit(pd.Series(np.exp(8 + 0.2 * rng.standard_normal(len(months))), index=months), supply, "pear")
    c.model.settled = True
    c.prices = c.actual = c.model.prices
    c._normal, c._slope = {}, {}
    return c


def test_grid_reproduces_the_production_model(pear):
    for cut in (ym(2022, 11), ym(2023, 2), ym(2023, 8)):
        base = pear.production(2023, cut)
        _, new, old = pear.grid(2023, cut)
        w, c = list(crops.WINDOWS).index("5y"), crops.CARRIES.index(0.8)
        same = np.where(base.stored, old[:, w, crops.SEASONS.index(1.0)], new[:, w, c, 0])
        np.testing.assert_allclose(same, base.value, atol=1e-9)


def test_grid_and_production_ignore_the_future(pear):
    cut = ym(2022, 11)
    before, grid = pear.production(2023, cut), pear.grid(2023, cut)[1:]
    pear.prices[pear.prices.index > cut] += 3
    s = pear.model.supply
    s.loc[s.index >= 2022, "production_kt"] *= 5  # 2022년 통계는 12월 하순에 나온다
    pear._normal, pear._slope = {}, {}
    pd.testing.assert_frame_equal(before, pear.production(2023, cut))
    for a, b in zip(grid, pear.grid(2023, cut)[1:]):
        np.testing.assert_allclose(a, b)


def test_fruit_backtest_hides_statistics_published_later(pear):
    f = pear.model
    f.settled = False
    before = fr.backtest(f, 2024, ("season_supply",))
    f.supply.loc[2023, "production_kt"] *= 5
    after = fr.backtest(f, 2024, ("season_supply",))
    early = before.cut <= ym(2023, 11)
    assert (before.season_supply[early] == after.season_supply[early]).all()
    assert (before.season_supply[~early] != after.season_supply[~early]).any()
    assert not f.settled  # 실제 예측에는 나온 통계를 바로 쓴다


def judged(gain: dict[int, float]) -> pd.Series:
    rows = [(y, c, c + h, h) for y in range(2017, 2027) for c in pd.period_range(ym(y - 1, 11), periods=6, freq="M")
            for h in (2, 5, 8)]
    df = pd.DataFrame(rows, columns=["year", "cut", "month", "h"]).assign(actual=0.0, base=np.log(1.10))
    df["new"] = [np.log(1.10 - gain[y] / 100) for y in df.year]
    return common.judge(df, ["new"]).iloc[0]


def test_judge_needs_both_periods_and_four_years():
    good = dict.fromkeys(range(2017, 2027), 1.0)
    assert judged(good).passed
    assert not judged(good | dict.fromkeys(range(2017, 2022), -1.0)).passed  # 고르는 기간에 나쁨
    assert not judged(good | {2022: -0.1, 2023: -0.1}).passed  # 5년 중 3년
    assert not judged(dict.fromkeys(range(2017, 2027), 0.2)).passed  # 0.3%p 미만


def test_only_the_selection_period_winner_can_pass():
    rows = [(y, ym(y - 1, 11), ym(y - 1, 11) + h, h) for y in range(2017, 2027) for h in (2, 5, 8)]
    df = pd.DataFrame(rows, columns=["year", "cut", "month", "h"]).assign(actual=0.0, base=0.10, a=0.05)
    df["b"] = np.where(df.year <= 2021, 0.08, 0.01)
    t = common.judge(df, ["a", "b"]).set_index("candidate")
    assert t.passed.a and t.meets_all.b and not t.passed.b


def test_residual_model_learns_only_from_finished_months():
    pytest.importorskip("sklearn")
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(1)
    rows = [(i, y, c, m) for i in ("onion", "pear") for y in range(2013, 2020)
            for c in pd.period_range(ym(y - 1, 11), ym(y, 10), freq="M") for m in pd.period_range(c + 1, ym(y, 12), freq="M")
            if m.year == y]
    df = pd.DataFrame(rows, columns=["item", "year", "cut", "month"])
    df["h"] = [(m - c).n for m, c in zip(df.month, df.cut)]
    df["stored"], df["base"] = df.month.dt.month <= 3, 0.0
    for f in crops.FEATURES[2:]:
        df[f] = rng.standard_normal(len(df))
    df["actual"] = rng.standard_normal(len(df)) / 10
    before = crops.residual(df)
    later = df.assign(actual=df.actual.where(df.month <= ym(2018, 6), 9.0))
    after = crops.residual(later)
    seen = df.cut <= ym(2018, 6)
    for name in ("resid_ridge", "resid_boost"):
        np.testing.assert_allclose(before[name][seen], after[name][seen])
        assert (before[name][~seen] != after[name][~seen]).any()


def test_persistence_uses_only_the_index_up_to_the_cut():
    months = pd.period_range("1980-01", "2020-12", freq="M")
    s = pd.Series(np.exp(np.random.default_rng(2).standard_normal(len(months)).cumsum() / 20), months)
    a = round2.Persistence(s, 3).ratio(ym(2015, 11), 4, True, True)
    assert 0 <= a <= 1.2
    s[s.index > ym(2015, 11)] *= 7
    assert round2.Persistence(s, 3).ratio(ym(2015, 11), 4, True, True) == a


def test_intervals_are_ordered_and_ignore_the_future():
    rng = np.random.default_rng(3)
    rows = [(str(c), str(c + h), h) for c in pd.period_range("2015-01", "2025-12", freq="M") for h in range(1, 13)]
    df = pd.DataFrame(rows, columns=["cut", "month", "h"]).assign(item="pork", base=0.0)
    df["year"], df["actual"] = df.month.str[:4].astype(int), rng.standard_normal(len(df)) / 10
    df = df[df.year <= 2026]
    a = round3.intervals(df)
    assert (a.low < a.high).all()
    df.loc[df.month > "2022-06", "actual"] *= 9
    b = round3.intervals(df)
    # 2022년 6월까지 결과가 나온 예측으로 만든 범위는 뒤의 가격이 바뀌어도 같다
    early = (a.to - a.h) <= ym(2022, 6).ordinal
    np.testing.assert_allclose(a.loc[early, ["low", "high"]], b.loc[early, ["low", "high"]])
    assert not np.allclose(a.loc[~early, "high"], b.loc[~early, "high"])


def test_metrics_on_known_values():
    df = pd.DataFrame({"actual": np.log([100.0, 200.0]), "base": np.log([110.0, 180.0]), "now": np.log([100.0, 100.0]),
                       "last_year": np.log([100.0, 100.0])})
    m = common.metrics(df, "base")
    assert m["MAPE"] == pytest.approx(10) and m["MAE"] == pytest.approx(15) and m["WAPE"] == pytest.approx(10)
    assert m["bias_pct"] == pytest.approx(0) and m["MASE"] == pytest.approx(0.3)
    assert m["direction3"] == 50  # 첫 달은 보합인데 상승으로 봤다


def test_record_replaces_the_same_experiment(tmp_path):
    t = pd.DataFrame([{"candidate": "a", "confirm_base": 10.0, "confirm": 9.0, "select_base": 10.0, "select": 9.0,
                       "better_years": 5, "december_base": 1.0, "december": 1.0, "gain_low": -2.0, "gain_high": -0.1,
                       "challenger": True, "passed": True}])
    path = tmp_path / "e.jsonl"
    common.record(path, "R9", "pear", t, {"a": "h"}, {})
    common.record(path, "R9", "pear", t.assign(passed=False), {"a": "h"}, {})
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [r["decision"] for r in rows] == ["REJECT"] and rows[0]["experiment_id"] == "R9-PEAR-a"


def test_ledger_grades_only_known_months():
    d = pd.DataFrame({"forecast_id": ["x", "y"], "item": "pear", "market": "wholesale", "month": ["2026-12", "2027-01"],
                      "mid": [110, 120], "low": [90, 100], "high": [130, 140], "model_version": "c",
                      "forecast_created_at": "2026-12-05", "data_cutoff": "2026-11", "horizon": [1, 2]})
    real = pd.Series({("pear", "wholesale", "2026-11"): 100.0, ("pear", "wholesale", "2026-12"): 125.0})
    g = ledger.grade(d, real).set_index("forecast_id")
    assert g.percentage_error.x == -12 and g.inside.x and g.directional_result.x
    assert g.loc["y", ["actual_price", "inside", "directional_result"]].isna().all()
