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


def test_wholesale_is_weighted_by_head_and_skips_off_grade():
    raw = pd.DataFrame({"auctYmd": ["20200101", "20200102", "20200102"], "CTotAmt": ["100", "200", "999"],
                        "CTotCnt": ["1", "3", "50"], "gradeNm": ["등외제외", "등외제외", "평균"]})
    assert ls.wholesale_prices(raw).to_dict() == {pd.Period("2020-01", freq="M"): 175.0}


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
    out = ls.forecast(p, 2026, ls.backtest(p), pd.Period("2025-11", freq="M"))
    assert out.groupby(["item", "market"]).size().eq(13).all()
    assert ((out.low <= out.mid) & (out.mid <= out.high)).all()
    assert (out[out.market == "wholesale"].mid % 10 == 0).all()


def test_outbreak_widens_only_near_pork_months():
    p = panel()
    p["wholesale"] *= np.exp(np.random.default_rng(0).normal(0, 0.03, len(p)))
    tested, cut = ls.backtest(p), pd.Period("2025-11", freq="M")
    usual = ls.forecast(p, 2026, tested, cut)
    wide = ls.forecast(p, 2026, tested, cut, pd.Period("2025-12", freq="M"))
    assert (usual.mid == wide.mid).all()
    changed = wide[(usual.high != wide.high) & (wide.market == "wholesale")]
    assert set(changed["item"]) == {"pork"}
    assert changed.month.astype(str).tolist() == ["2026-01", "2026-02", "2026-03", "2026-04"]
