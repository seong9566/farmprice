import numpy as np
import pandas as pd
import pytest

from farmprice.model import livestock as ls


def panel(months=120):
    idx = pd.period_range("2016-01", periods=months, freq="M")
    season = np.array([0.1 * np.sin(2 * np.pi * m.month / 12) for m in idx])
    frames = [pd.DataFrame({"month": idx, "item": item, "wholesale": base * np.exp(season),
                            "retail": base / 2 * np.exp(season)})
              for item, base in (("beef", 20000), ("pork", 5000))]
    return pd.concat(frames, ignore_index=True)


def hold(histories, steps):
    """AI 모델 대신 마지막 가격을 그대로 돌려준다."""
    return np.array([[h[-1]] * steps for h in histories])


def test_wholesale_uses_the_same_basis_as_krei():
    beef = pd.DataFrame({"reqStartYmd": "20200101", "gradeNm": ["등외제외", "등외제외", "평균"],
                         "judgeBreedNm": ["한우", "전체", "한우"], "judgeSexNm": ["거세", "전체", "거세"],
                         "CTotAmt": ["200", "150", "190"]})
    assert ls.wholesale_prices(beef, "beef").to_dict() == {pd.Period("2020-01", freq="M"): 200}
    pork = pd.DataFrame({"reqStartYmd": ["20200101"] * 3, "gradeNm": "등외제외", "skinNm": ["전체", "탕박", "탕박"],
                         "CTotAmt": "60", "c_1101eTotAmt": ["52", "50", "51"]})
    assert ls.wholesale_prices(pork, "pork").to_dict() == {pd.Period("2020-01", freq="M"): 51}


def test_prediction_adds_season_and_ignores_later_prices():
    p = panel()
    prices = ls.log_prices(p, "pork", "wholesale")
    cut = pd.Period("2024-06", freq="M")
    full = ls.predict(prices, "pork", cut, cut + 6)
    known_only = ls.predict(prices[prices.index <= cut], "pork", cut, cut + 6)
    pd.testing.assert_frame_equal(full, known_only)
    actual = full.month.map(prices)
    assert (full.log_price - actual).abs().max() < 0.01  # 계절만 있는 가격은 거의 그대로 맞힌다
    beef = ls.predict(ls.log_prices(p, "beef", "wholesale"), "beef", cut, cut + 6)
    move = beef.log_price - beef.log_current
    assert np.allclose(move * 2, full.log_price - full.log_current)


def test_only_months_after_a_gap_are_used():
    p = panel()
    p.loc[(p["item"] == "pork") & (p.month == pd.Period("2020-05", freq="M")), "wholesale"] = np.nan
    assert ls.log_prices(p, "pork", "wholesale").index[0] == pd.Period("2020-06", freq="M")
    with pytest.raises(ValueError, match="이어진 가격"):
        cut = pd.Period("2022-01", freq="M")
        ls.predict(ls.log_prices(p, "pork", "wholesale"), "pork", cut, cut + 3)


def test_forecast_has_ordered_range_for_every_month():
    p = panel()
    p["wholesale"] *= np.exp(np.random.default_rng(0).normal(0, 0.03, len(p)))
    out = ls.forecast(p, pd.Period("2026-12", freq="M"), ls.backtest(p, hold), pd.Period("2025-11", freq="M"), hold)
    assert out.groupby(["item", "market"]).size().eq(13).all()
    assert ((out.low <= out.mid) & (out.mid <= out.high)).all()
    assert (out[out.market == "wholesale"].mid % 10 == 0).all()


def test_only_pork_wholesale_is_blended_with_ai_seeing_known_prices():
    p = panel()
    seen = []

    def ai(histories, steps):
        seen.extend(len(h) for h in histories)
        return hold(histories, steps)

    out = ls.backtest(p, ai)
    first = ls.log_prices(p, "pork", "wholesale").index[0]
    pork = out[(out["item"] == "pork") & (out.market == "wholesale")]
    assert seen == [(c - first).n + 1 for c in pork.cut.unique()]
    row = pork[pork.h == 3].iloc[0]
    alone = ls.predict(ls.log_prices(p, "pork", "wholesale"), "pork", row.cut, row.month).log_price.iloc[-1]
    assert np.isclose(row.log_price, (alone + row.log_current) / 2)
    retail = out[(out["item"] == "pork") & (out.market == "retail") & (out.cut == row.cut) & (out.h == 3)].iloc[0]
    assert np.isclose(retail.log_price - retail.log_current, alone - row.log_current)


def test_beef_wholesale_range_also_uses_errors_before_2017():
    p = panel(228)
    p["month"] = list(pd.period_range("2006-01", periods=228, freq="M")) * 2
    noise = np.random.default_rng(0).normal(0, 1, len(p)) * np.where(p.month.dt.year < 2017, 0.10, 0.02)
    for market in ls.MARKETS:
        p[market] *= np.exp(noise)
    tested, cut = ls.backtest(p, hold), p.month.max()
    assert tested.month.dt.year.min() == ls.FIRST_YEAR  # 화면의 정확도는 그대로 2017년부터 잰다
    out = ls.forecast(p, cut + 12, tested, cut, hold)
    width = np.log(out.high / out.mid).groupby([out["item"], out.market]).first()
    assert width["beef", "wholesale"] > width["beef", "retail"] * 1.5

    prices = ls.log_prices(p, "beef", "wholesale")
    past = ls.range_errors(prices, "beef", "wholesale", tested)
    assert past.month.dt.year.min() == ls.RANGE_FROM["beef", "wholesale"]
    recent = past[past.month.dt.year >= ls.FIRST_YEAR].reset_index(drop=True)
    same = tested[(tested["item"] == "beef") & (tested.market == "wholesale")].reset_index(drop=True)
    pd.testing.assert_series_equal(recent.log_price, same.log_price)
