"""9차 연구 코드: 새 자료가 공개되기 전에 쓰이지 않는지, 결합 가중치, 실전 기록의 날짜와 되돌릴 수 없음."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "scripts/research/r9"), str(ROOT / "scripts/research/r8"), str(ROOT / "scripts/research/r7")]
pytest.importorskip("lightgbm")
pytest.importorskip("holidays")
pytest.importorskip("scipy")
import frame9
import live9
import stack9


@pytest.fixture
def series():
    day = pd.bdate_range("2018-01-01", "2021-06-30")
    return pd.DataFrame({"key": "tomato", "date": day, "x": np.log(2000 + 300 * np.sin(np.arange(len(day)) / 40))})


def base(series):
    return pd.DataFrame({"key": "tomato", "date": series.date, "now": series.x})


def test_outlook_is_used_only_from_the_day_after_it_was_posted(series):
    k = pd.DataFrame([{"item": "tomato", "pub": "2021-03-31", "issue": "2021-04", "goal": f"2021-0{4 + j}", "k": j, "ship": 5.0, "area": np.nan, "price": 2200.0, "prev": 2000.0, "ly": 2100.0} for j in range(2)])
    f = base(series)
    r = frame9.krei_features(f, frame9.krei_rows(k), series).set_index(f.date)
    assert r.loc[:"2021-03-31", "kr_ship0"].isna().all()
    assert r.loc["2021-04-01", "kr_ship0"] == 5.0
    assert r.loc["2021-04-01", "kr_ship_t_m1"] == 5.0  # 다음 달(5월) 전망


def test_volume_features_ignore_the_last_two_days(series):
    rng = np.random.default_rng(0)
    v = pd.DataFrame({"key": "tomato", "date": series.date, "kg": rng.uniform(900, 1100, len(series)), "amount": rng.uniform(1.8e6, 2.2e6, len(series))})
    arr = pd.DataFrame({"key": "tomato", "target": "w", "date": series.date, "model": rng.normal(size=len(series)), "last_year": 0.0})
    f, day = base(series), pd.Timestamp("2021-06-16")
    a = frame9.volume_features(f, v, arr).set_index(f.date).loc[day]
    late = v.date > day - pd.Timedelta(days=frame9.VLAG)
    v2, arr2 = v.copy(), arr.copy()
    v2.loc[late, ["kg", "amount"]] *= 5
    arr2.loc[late, "model"] += 9
    b = frame9.volume_features(f, v2, arr2).set_index(f.date).loc[day]
    assert a.notna().sum() >= 5
    pd.testing.assert_series_equal(a, b)


def test_ai_path_starts_after_the_base_day(series):
    f = base(series)
    d = f.date.iloc[-60]
    fm = pd.DataFrame([{"key": "tomato", "date": str(d.date()), **{f"c{j}": 0.01 * j for j in range(1, 96)}}])
    r = frame9.fm_features(f, fm).set_index(f.date)
    assert r.loc[: d - pd.Timedelta(days=1), "fm_d7"].isna().all()
    assert r.loc[d, "fm_d7"] == pytest.approx(0.05)  # 영업일로 다섯 걸음


def test_weights_are_nonnegative_and_find_the_good_expert():
    rng = np.random.default_rng(1)
    E = np.column_stack([rng.normal(0, 1, 600), rng.normal(0, 0.1, 600), rng.normal(0.5, 1, 600)])
    w = stack9.solve(E, np.ones(3) / 3, 0.01)
    assert w.min() >= 0 and w.sum() == pytest.approx(1) and w[1] > 0.8


def test_stack_uses_only_answers_known_before_the_year():
    day = pd.bdate_range("2014-01-01", "2018-12-31")
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"key": "a", "cat": "c", "date": day, "known": day + pd.Timedelta(days=10), "y": rng.normal(size=len(day)), "lgbs": rng.normal(size=len(day)), "krid": rng.normal(size=len(day))})
    d2 = d.copy()
    d2.loc[d2.known >= "2018-01-01", "y"] = 50.0
    a, b = stack9.fit_predict(d, last=2018)[0].r9, stack9.fit_predict(d2, last=2018)[0].r9
    pd.testing.assert_series_equal(a, b)


def test_seven_days_ahead_counts_from_the_issue_day_not_the_last_survey():
    st = pd.DataFrame({"key": ["tomato"], "observed_at": [pd.Timestamp("2026-12-24").date()], "published_at": [pd.Timestamp("2026-12-25").date()], "state": ["정상"]}).set_index("key")
    e = pd.DataFrame([{"key": "tomato", "now": np.log(1000.0), "target": t, "r9": r} for t, r in (("d1", 0.01), ("d3", 0.03), ("d7", 0.07), ("d14", 0.14), ("d30", 0.30), ("m1", 0.2))])
    meta = pd.DataFrame({"key": ["tomato"], "ko": ["토마토"], "unit": ["kg"], "cat": ["fruitveg"]}).set_index("key")
    rows = {r["target_name"]: r for r in live9.make(e, st, meta, {}, datetime(2026, 12, 28, 16, tzinfo=live9.KST), "abc")}
    assert rows["d7"]["target_start"] == "2027-01-04"
    assert rows["d7"]["predicted_price"] == pytest.approx(1000 * np.exp(0.11), abs=0.1)  # 관측일에서 11일 뒤
    assert rows["m1"]["target_start"] == "2027-01-01" and rows["d30"]["beyond_30d"]
    assert all(r["future_status"] == "순수 미래" for r in rows.values())


def test_stale_series_gets_no_forecast():
    day = pd.bdate_range("2026-01-01", "2026-12-01")
    s = pd.DataFrame({"key": "a", "date": day, "x": np.log(np.linspace(100, 110, len(day)))})
    assert live9.status(s, pd.Timestamp("2026-12-28")).state.iat[0] == "중단"


def test_changed_past_record_is_refused(tmp_path):
    f = tmp_path / "forecasts.jsonl"
    assert live9.append(f, [{"forecast_id": "1", "predicted_price": 10}, {"forecast_id": "2", "predicted_price": 20}]) == 2
    assert live9.append(f, [{"forecast_id": "2", "predicted_price": 99}]) == 0
    rows = [json.loads(x) for x in f.open(encoding="utf8")]
    rows[0]["predicted_price"] = 11
    f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf8")
    with pytest.raises(SystemExit):
        live9.append(f, [{"forecast_id": "3", "predicted_price": 30}])


def test_answer_waits_until_the_whole_target_period_is_observed():
    x = pd.Series(np.log([100.0] * 10), pd.bdate_range("2027-01-04", periods=10))
    assert np.isnan(live9.actual(x, pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-31")))
    assert live9.actual(x, pd.Timestamp("2027-01-08"), pd.Timestamp("2027-01-08")) == pytest.approx(100)


def test_year_ahead_uses_only_past_days_of_unfinished_month():
    """열두 달 뒤의 '1년 전 달'은 이번 달이다. 기준일 뒤의 가격을 바꿔도 특징이 같아야 한다(독립 감사에서 찾은 누수)."""
    import frame9 as F9

    day = pd.bdate_range("2021-01-01", "2024-06-28")
    rng = np.random.default_rng(1)
    s = pd.DataFrame({"key": "a", "date": day, "x": 7 + rng.normal(0, 0.02, len(day)).cumsum()})
    f = pd.DataFrame({"key": "a", "date": day})
    cut = pd.Timestamp("2024-06-12")
    t = s.copy()
    t.loc[t.date > cut, "x"] += 1.0
    a, b = F9.year_ahead(f, s), F9.year_ahead(f, t)
    cols, past = ["U_m12", "N_m12", "L_m12"], f.date <= cut
    pd.testing.assert_frame_equal(a.loc[past, cols], b.loc[past, cols])
    assert a.L_m12.notna().all()


def test_outlook_area_word_is_not_a_decrease():
    import krei9 as K9

    assert K9.signed("7", "출하면적") == 7
    assert K9.signed("7", "적을") == -7
