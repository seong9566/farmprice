"""2차 연구 코드의 시험: 유출, 기간 계산, 단위, 월보 발표 시점, 확률, 구매 시뮬레이션, 예측 이력."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "research" / "r2"))
import apple_grade  # noqa: E402
import auction_lead as G  # noqa: E402
import cut_lags  # noqa: E402
import daily as D  # noqa: E402
import direction as X  # noqa: E402
import fetch_garak  # noqa: E402
import fetch_isd  # noqa: E402
import fetch_krei  # noqa: E402
import frost_hourly as W  # noqa: E402
import frost_orchard  # noqa: E402
import import_cost  # noqa: E402
import judge as J  # noqa: E402
import krei_reports as K  # noqa: E402
import krei_test  # noqa: E402
import livestock_formal as LF  # noqa: E402
import purchase as P  # noqa: E402
import record as R  # noqa: E402
import settlement as T  # noqa: E402
import settlement_formal as TF  # noqa: E402
import shadow  # noqa: E402
import shock_relative  # noqa: E402
import short_term as S  # noqa: E402


@pytest.fixture(scope="module")
def day():
    """2010~2026년 평일 가격. 주말과 설 연휴 한 주는 조사가 없다."""
    dates = pd.bdate_range("2010-01-04", "2026-12-22")
    dates = dates[~((dates.month == 2) & (dates.day <= 7))]
    rng = np.random.default_rng(1)
    season = 0.3 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    price = 7 + season + np.cumsum(rng.normal(0, 0.012, len(dates))) * 0.5
    return pd.DataFrame({"price": price, "mid": price - 0.1, "seoul": price + 0.02, "spread": 0.05}, index=dates)


# ------------------------------------------------------------ 기간과 유출


def test_targets_wait_for_the_next_survey_but_not_too_long(day):
    p, t = day.price, D.targets(day.price)
    friday = pd.Timestamp("2024-05-03")
    assert t.d1[friday] == p[pd.Timestamp("2024-05-06")]  # 토요일 목표는 월요일 조사로
    before = pd.Timestamp("2024-01-31")
    assert np.isnan(t.d1[before])  # 이레 넘게 조사가 없으면 채점하지 않는다
    assert np.isnan(t.d7[p.index[-1]]) and np.isnan(t.next_month[p.index[-1]])
    march = np.exp(p[(p.index >= "2024-03-01") & (p.index < "2024-04-01")]).mean()
    assert np.exp(t.next_month[pd.Timestamp("2024-02-20")]) == pytest.approx(march)
    week = p[(p.index > friday) & (p.index <= friday + pd.Timedelta(days=7))]
    assert np.exp(t.avg7[friday]) == pytest.approx(np.exp(week).mean())


@pytest.mark.parametrize("target", ["d7", "d30", "d365", "avg30", "next_month"])
def test_features_ignore_the_future(day, target):
    cut = pd.Timestamp("2022-06-15")
    changed = day.copy()
    changed.loc[changed.index > cut] += 3
    a, b = (S.frame(x, "onion", target).loc[:cut, S.FEATURES] for x in (day, changed))
    pd.testing.assert_frame_equal(a, b)


def test_training_uses_only_answers_already_published(day):
    when = pd.Timestamp("2022-01-01")
    for target in ("d30", "avg30", "next_month"):
        f = S.frame(day, "onion", target)
        used = f.index[S.learnable(f.index, f.y.to_numpy(), target, when)]
        assert (D.target_end(used, target) < when).all()
    assert used.max() < pd.Timestamp("2021-12-01")  # 다음 달 평균은 12월에 정해지지 않은 1월 가격을 못 쓴다


def test_predictions_ignore_the_future(day):
    cut = pd.Timestamp("2018-06-15")
    changed = day.copy()
    changed.loc[changed.index > cut] += 2
    a, b = (S.run_target({"onion": S.frame(x, "onion", "d30"), "pear": S.frame(x, "pear", "d30")}, "d30", 2017, 2018)
            for x in (day, changed))
    keep = ["last", "season", "ridge", "lgbm", "blend"]
    pd.testing.assert_frame_equal(a.loc[a.date <= cut, keep], b.loc[b.date <= cut, keep])


def test_one_variety_grade_and_unit_make_the_series():
    def rows(date, variety, grade, unit_sz, price, unit="kg"):
        return [{"exmn_ymd": date, "sgg_cd": c, "se_nm": "중도매", "grd_nm": grade, "unit": unit, "vrty_nm": variety,
                 "unit_sz": unit_sz, "exmn_dd_avg_prc": price} for c in D.CITIES]

    raw = pd.DataFrame(rows("20240102", "후지", "상품", 10, 50000) + rows("20240102", "홍로", "상품", 10, 90000)
                       + rows("20240102", "후지", "중품", 10, 40000) + rows("20240103", "후지", "상품", 5, 26000)
                       + rows("20240103", "후지", "상품", 5, 26000) + rows("20240104", "홍로", "상품", 10, 90000))
    d = D.daily_index(raw, "apple")
    assert np.exp(d.price).round().tolist() == [5000, 5200]  # 상자 무게로 나누고, 겹친 줄과 홍로는 뺀다


# ------------------------------------------------------------ 정산정보


def trade(date, qty, won, **more):
    return {"SALEDATE": date, "WHSALCD": "110001", "CMPCD": "1", "SMALL": "03", "SMALLNAME": "저장양파", "DANQ": "15", "POJCD": "1", "STD": "",
            "SIZECD": "1", "LVCD": "11", "LVNAME": "특", "SANCD": "1", "SANNAME": "전라남도 무안군", "TOTQTY": str(qty), "TOTAMT": str(qty * won),
            "MINAMT": "1", "MAXAMT": "1", "AVGAMT": str(won * 15), **more}


def test_settlement_price_is_per_kg_and_repeats_count_once(tmp_path):
    same = trade("20200106", 150, 1000)
    lines = [same, same, trade("20200106", 450, 800, LVNAME="중"), trade("20200107", 0, 800), trade("20200108", 300, 900)]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
    d, quality = T.read(tmp_path)
    out = T.by_day(d)
    assert quality["exact_duplicates"] == 1 and quality["nonpositive"] == 1
    assert out.qty.tolist() == [600, 300]  # 거래가 없던 날은 0이 아니라 줄이 없다
    assert out.won.iloc[0] == pytest.approx(850) and out.high_share.iloc[0] == pytest.approx(0.25)


def test_settlement_features_ignore_the_future(day):
    d = day.loc["2020":"2022"]
    rng = np.random.default_rng(0)
    t = pd.DataFrame({"qty": rng.uniform(5e5, 1e6, len(d)), "won": np.exp(d.price) * 0.9, "high_share": 0.8, "origin_hhi": 0.4}, index=d.index)
    cut = pd.Timestamp("2021-06-15")
    changed = t.copy()
    changed.loc[changed.index > cut, ["qty", "won"]] *= 5
    pd.testing.assert_frame_equal(T.features(t, d.price).loc[:cut], T.features(changed, d.price).loc[:cut])


def fruit(date, kind, size, kg, won, box="10", level="특"):
    return trade(date, kg, won, SMALLNAME=kind, SIZENAME=size, DANQ=box, LVNAME=level)


def test_fruit_volume_is_split_by_variety_size_and_grade(tmp_path):
    lines = [fruit("20250106", "후지", "35내", 100, 6000), fruit("20250106", "후지", "60내", 300, 3000), fruit("20250106", "후지", "20개이하", 50, 8000, "5"),
             fruit("20250106", "후지", ".", 50, 5000), fruit("20250106", "후지", "40내(5단위)", 100, 5000, level="등외"),
             fruit("20250106", "홍로", "35내", 400, 5000), fruit("20250106", "후지", "35내", 10, 900000)]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
    d, quality = TF.read(tmp_path)
    out = TF.by_day(d, "apple").iloc[0]
    assert quality["odd_price"] == 1
    assert out.main_kg == 600 and out.qty == 1000  # 후지만, 모든 품종
    assert out.big_share == pytest.approx(150 / 550)  # 크기를 모르는 거래는 뺀다
    assert out.good_kg == 200  # 특·상이면서 작지 않은 것
    assert out.size_gap == pytest.approx(np.log((100 * 6000 + 50 * 8000) / 150) - np.log(3000))


def test_vegetable_volume_leaves_out_imports_and_peeled(tmp_path):
    lines = [trade("20250106", 100, 1000), trade("20250106", 50, 900, SMALLNAME="양파(수입)"), trade("20250106", 30, 1500, SMALLNAME="깐양파"),
             trade("20250106", 20, 1500, SMALLNAME="자주양파")]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
    out = TF.by_day(TF.read(tmp_path)[0], "onion").iloc[0]
    assert out.qty == 100 and out.won == 1000 and out.import_share == pytest.approx(50 / 200)


def test_formal_signals_use_only_finished_days(day):
    d = day.loc["2020":"2022"]
    rng = np.random.default_rng(0)
    names = ["qty", "won", "good_kg", "high_share", "top_share", "origin_hhi", "import_share", "big_share", "size_gap"]
    t = pd.DataFrame(rng.uniform(0.2, 0.8, (len(d), len(names))), d.index, names)
    cut = pd.Timestamp("2021-06-15")
    changed = t.copy()
    changed.loc[changed.index >= cut] *= 1.7  # 그날 거래도 그날에는 모른다
    pd.testing.assert_frame_equal(TF.features(t, d.price, "pear").loc[:cut], TF.features(changed, d.price, "pear").loc[:cut])


def test_holiday_window_ends_before_the_day():
    days = pd.DatetimeIndex(["2025-08-31", "2025-09-06", "2025-10-05", "2025-10-06"])
    assert TF.before_holiday(days).tolist() == [False, True, True, False]


def test_livestock_must_beat_every_baseline_and_the_unseen_years():
    dates = pd.bdate_range("2023-04-03", "2026-12-01")
    rng = np.random.default_rng(0)
    actual = 10 + rng.normal(0, 0.01, len(dates))
    g = pd.DataFrame({"date": dates, "actual": actual, "goal": dates.to_period("M").astype(str), LF.MAIN: actual + 0.02, LF.SIMPLE: actual + 0.03,
                      "B0_last": actual + 0.04, "B1_ma7": actual + 0.04, "B5_oper": actual + 0.05})
    assert set(LF.decide(g, "d14", "beef").final) == {"PASS"}
    assert set(LF.decide(g.assign(B1_ma7=actual + 0.0201), "d14", "beef").final) == {"REJECT"}  # 7일 평균과 같으면 탈락
    assert set(LF.decide(g.assign(**{LF.SIMPLE: actual + 0.01}), "d14", "beef").final) == {"REJECT"}  # 단순한 방법이 나으면 탈락


def test_pork_needs_seven_of_eight_years():
    dates = pd.bdate_range("2019-10-01", "2026-12-01")
    actual = 10 + np.random.default_rng(0).normal(0, 0.01, len(dates))
    g = pd.DataFrame({"date": dates, "actual": actual, "goal": dates.to_period("M").astype(str), LF.MAIN: actual + 0.02, LF.SIMPLE: actual + 0.03,
                      "B0_last": actual + 0.04, "B1_ma7": actual + 0.04, "B5_oper": actual + 0.05})
    worse = lambda *years: g.assign(B0_last=np.where(dates.year.isin(years), actual + 0.015, g.B0_last))  # noqa: E731
    assert set(LF.decide(worse(2025), "d14", "pork").final) == {"PASS"}
    assert set(LF.decide(worse(2024, 2025), "d14", "pork").final) == {"REJECT"}


def test_livestock_shadow_never_rewrites(tmp_path):
    p = pd.DataFrame({"date": pd.to_datetime(["2026-12-21", "2026-12-22"]), "target": "d30", LF.MAIN: 10.0, "B0_last": 10.1, "B1_ma7": 10.2})
    path = tmp_path / "s.jsonl"
    LF.shadow(p, "beef", path)
    first = path.read_text(encoding="utf-8")
    LF.shadow(p.assign(**{LF.MAIN: 11.0}), "beef", path)
    assert path.read_text(encoding="utf-8") == first and len(first.splitlines()) == 1


# ------------------------------------------------------------ 월보


def test_report_numbers():
    page = [(5, "양파가격전망10월양파도매가격은전월보다높은상품kg당1,150~1,250원내외로전망된다.")]
    out = K.price_outlook(page, "onion", 10, 2022)
    assert (out["price_low"], out["price_high"]) == (1150, 1250)
    box = [(2, "10월후지도매가격은전년(2만5천원)보다높은상품10kg상자에3만~3만3천원으로전망된다.")]
    assert K.price_outlook(box, "apple", 10, 2018)["price_low"] == 3000
    year = [(8, "9월도매가격전월대비보합세전망양파2016년산저장양파증가로전년보다낮을전망")]
    assert K.price_outlook(year, "onion", 9, 2016) == {}  # 연도를 가격으로 읽지 않는다
    assert K.stock([(7, "9월말재고량은전년및평년보다각각11%,10%적은4만톤")])["stock_yoy"] == -11
    assert K.stock([(7, "재고량:8만9천톤(전년대비8.9%,평년대비1.1%증가)입고량:9만9천톤(전년대비9.2%증가)")])["stock_yoy"] == 8.9
    assert K.stock([(7, "재고량은많다.재배면적은전년보다24%증가")]) == {}
    ship = K.shipments([(3, "12월및내년1월이후사과출하량은후지생산량이줄어전년대비각각28%,31%감소")], 12)
    assert (ship["ship_now"], ship["ship_later"]) == (-28, -31)


def test_report_features_wait_for_publication(day):
    r = pd.DataFrame({"published_at": pd.date_range("2019-01-04", periods=30, freq="MS") + pd.Timedelta(days=4), "price_low": 1000.0,
                      "price_high": 1100.0, "price_basis": "양파", "price_trend": 0.0, "stock_yoy": 5.0, "ship_now": np.nan, "ship_later": np.nan})
    r["target_month"] = r.published_at.dt.to_period("M").astype(str)
    a = krei_test.report_features(r, day.price)
    assert all(a.index[i] >= d for i, d in enumerate(r.published_at[-len(a):]))
    cut = pd.Timestamp("2020-06-20")
    price, late = day.price.copy(), r.copy()
    price[price.index > cut] += 2
    late.loc[late.published_at > cut, ["price_low", "price_high", "stock_yoy"]] *= 3
    pd.testing.assert_frame_equal(a.loc[:cut], krei_test.report_features(late, price).loc[:cut])


def test_interrupted_download_resumes(tmp_path):
    class Session:
        calls = 0

        def get(self, url, timeout):
            Session.calls += 1
            if Session.calls == 1:
                raise fetch_krei.requests.ConnectionError
            return type("R", (), {"content": b"%PDF-1", "raise_for_status": lambda self: None})()

    s = Session()
    assert fetch_krei.download("veg", "20200101", "1", tmp_path, s)  # 한 번 끊겨도 다시 받는다
    assert not fetch_krei.download("veg", "20200101", "1", tmp_path, s) and Session.calls == 2
    assert [f.name for f in (tmp_path / "veg").iterdir()] == ["20200101.pdf"]


# ------------------------------------------------------------ 방향 확률과 급등락


def test_probabilities_sum_to_one_and_calibration_never_sees_the_future(day, monkeypatch):
    monkeypatch.setattr(X, "FIRST", 2015)
    cut = pd.Timestamp("2018-06-15")
    changed = day.copy()
    changed.loc[changed.index > cut] += 2
    a, b = (X.run_direction(({"onion": x}, 7, "2"), last=2018) for x in (day, changed))
    p = a[list(X.CLASSES)]
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    assert (p >= 0).all().all()
    key = ["model", "date"]
    a, b = (x[(x.date <= cut - pd.Timedelta(days=11))].set_index(key)[list(X.CLASSES)].sort_index() for x in (a, b))
    pd.testing.assert_frame_equal(a, b)


def test_extreme_move_needs_the_whole_window():
    p = pd.Series(np.log([100, 106, 100, 90.0]), pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-08", "2024-01-20"]))
    up, down = X.extreme(p, 7, 1), X.extreme(p, 7, -1)
    assert np.exp(up[0]) == pytest.approx(1.06) and np.exp(down[0]) == pytest.approx(1.0)
    assert np.isnan(up[3])


def test_overlapping_days_are_not_independent():
    days = pd.Series(pd.bdate_range("2024-01-01", "2024-01-31"))
    assert X.spells(days, 30) == 2 and X.spells(days, 7) == 5


# ------------------------------------------------------------ 채택 판정


def test_judge_needs_enough_windows_and_years(day):
    d = S.frame(day, "onion", "d30").loc["2017":"2026"]
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"date": d.index, "now": d.now, "actual": d.now + d.y, "last": d.now}).dropna()
    d["good"] = d.actual + rng.normal(0, 0.005, len(d))
    d["bad"] = d["last"] + 0.2
    j = J.judge(d, "d30", ["good", "bad"]).set_index("candidate")
    assert j.decision.to_dict() == {"good": "PASS", "bad": "REJECT"}
    few = d[(d.date.dt.month <= 2) | (d.date.dt.year < 2022)]
    assert J.judge(few, "d30", ["good", "bad"]).set_index("candidate").decision["good"] == "HOLD"


# ------------------------------------------------------------ 구매 시뮬레이션


def market(price, signals=None):
    days = pd.date_range("2024-01-01", periods=len(price))
    b = P.Business("시험", 10, 30, 1000, 10, 14)
    sig = signals or [{"up": 0, "down": 0, "rise": 0, "vs_mean": 0, "up_base": 0}] * len(price)
    return days, np.asarray(price, float), days.dayofweek < 5, P.demand(days, 10), sig, b


@pytest.mark.parametrize("strategy", "ABCDEFG")
def test_stock_is_conserved(strategy):
    rng = np.random.default_rng(0)
    sig = [{"up": u, "down": 1 - u, "rise": u - 0.5, "vs_mean": 0.5 - u, "up_base": 0} for u in rng.uniform(size=200)]
    days, price, open_, need, sig, b = market(rng.uniform(800, 1200, 200), sig)
    r = P.simulate(days, price, open_, need, sig, strategy, b, 0.03, 20)
    assert r["start"] + r["bought"] == pytest.approx(r["sold"] + r["shrunk"] + r["wasted"] + r["left"])
    assert r["sold"] + r["short"] == pytest.approx(need.sum())
    assert r["peak_stock"] <= b.room_days * b.daily_kg + 1e-6
    assert P.perfect(days, price, open_, need, b, 0.03) <= r["total"] + r["start"] * price.max()


def test_running_out_costs_money_and_leftovers_are_valued():
    days, price, open_, need, sig, b = market([1000] * 60)
    closed = np.zeros(60, bool)
    r = P.simulate(days, price, closed, need, sig, "A", b, 0, 90)
    assert r["short_days"] > 50 and r["shortage"] == pytest.approx(r["short"] * 1300)
    old = P.simulate(days, price, closed, need * 0, sig, "A", b, 0, 5)
    assert old["wasted"] == pytest.approx(old["start"]) and old["left"] == 0
    flat = P.simulate(days, price, open_, need, sig, "A", b, 0, 90)
    assert flat["total"] - flat["delivery"] - flat["storage"] - flat["finance"] - flat["shortage"] == pytest.approx(flat["sold"] * 1000)


def test_purchases_do_not_look_ahead():
    """앞날의 가격과 신호를 바꿔도 그 전까지 산 것이 같다."""
    rng = np.random.default_rng(0)
    sig = [{"up": u, "down": 0, "rise": u - 0.5, "vs_mean": 0, "up_base": 0} for u in rng.uniform(size=120)]
    days, price, open_, need, sig, b = market(rng.uniform(800, 1200, 120), sig)
    cut = 60
    for s in "ABCDEFG":
        a = P.simulate(days, price, open_, need, sig, s, b, 0.03, 60)
        later = np.concatenate([price[:cut], price[cut:] * 3])
        other = [*sig[:cut], *[x | {"up": 1 - x["up"], "rise": -x["rise"]} for x in sig[cut:]]]
        c = P.simulate(days, later, open_, need, other, s, b, 0.03, 60)
        np.testing.assert_array_equal(a["log"][:cut], c["log"][:cut])


# ------------------------------------------------------------ 예측 이력


def forecast(cut="2024-03-04", period="d7", **more):
    return shadow.row("onion", "ridge", "challenger", pd.Timestamp(cut), "abc", "2024-03-04T00:00:00+00:00", "code", target_period=period,
                      target_date="2024-03-11", horizon=7, **more)


def test_ledger_is_append_only(tmp_path):
    f = tmp_path / "forecasts.jsonl"
    assert shadow.append(f, [forecast(predicted_price=1000.0), forecast("2024-03-05", predicted_price=1100.0)]) == 2
    first = f.read_text(encoding="utf-8")
    assert shadow.append(f, [forecast(predicted_price=9.0)]) == 0  # 같은 예측을 다른 값으로 다시 쓰지 않는다
    assert shadow.append(f, [forecast("2024-03-06", predicted_price=1.0)]) == 1
    assert f.read_text(encoding="utf-8").startswith(first)
    f.write_text(first.replace("1000.0", "1200.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="바뀌었습니다"):
        shadow.append(f, [forecast("2024-03-07", predicted_price=1.0)])


def test_scoring_waits_for_the_price_and_leaves_forecasts_alone(tmp_path, day, monkeypatch):
    made = [forecast("2024-05-07", predicted_price=1000.0, prediction_lower=1.0, prediction_upper=1e6),
            forecast("2024-05-07", "direction_d14", probability_up=0.2, probability_flat=0.5, probability_down=0.3),
            forecast("2024-05-07", "shock_up7", risk_probability=0.1), forecast("2026-12-22", predicted_price=1000.0)]
    shadow.append(tmp_path / "forecasts.jsonl", made)
    before = (tmp_path / "forecasts.jsonl").read_bytes()
    monkeypatch.setattr(D, "load", lambda data_dir, item: day)
    assert shadow.score(tmp_path, tmp_path) == 3  # 마지막 예측은 아직 정답이 없다
    assert shadow.score(tmp_path, tmp_path) == 0
    assert (tmp_path / "forecasts.jsonl").read_bytes() == before
    s = shadow.read(tmp_path / "scores.jsonl")[0]
    assert s["actual_price"] == pytest.approx(float(np.exp(day.price[pd.Timestamp("2024-05-14")])), abs=0.1) and s["inside"]


def test_revised_input_changes_the_data_version(day):
    revised = day.copy()
    revised.iloc[100, 0] += 0.01
    assert shadow.data_version(day) == shadow.data_version(day.copy()) != shadow.data_version(revised)


# ------------------------------------------------------------ 가락시장 경매 결과와 실험 기록


def test_auction_files_with_different_separators(tmp_path):
    """해마다 구분 기호가 다르다. 수입, 깐 양파, 다른 품종은 국산 상품 경락가에 섞지 않는다."""
    old = '"품목명";"단위";"등급";"가격";"산지";"친환경구분";"입력일"\n"[양파]저장양파";"15kg";"특(1등)";"15000";"전남 무안군";"일반";"20190103"\n'
    new = ("품목명,단위,등급,가격,산지,친환경구분,입력일,\n양파,12kg,특(1등),12000,전라남도 무안군,일반,20241202,\n"
           "양파,12kg,특(1등),6000,중국,일반,20241202,\n배추,10kg,특(1등),9000,전라남도 해남군,일반,20241202,\n")
    wrong = '"품목명","단위","등급"\n"[양파]깐양파","10kg","특(1등)","30000","전남 무안군","일반","20210105"\n'
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for name, text in {"old.csv": old, "new.csv": new, "wrong.csv": wrong}.items():
            z.writestr(name, text.encode("cp949"))
    d = fetch_garak.extract(tmp_path)
    onion = G.pick(d, "onion")
    assert sorted(onion.won) == [1000, 1000]  # 상자 가격이 아니라 kg당
    assert set(onion.date.dt.year) == {2019, 2024}


def test_auction_signals_ignore_the_future(day):
    rng = np.random.default_rng(3)
    auction = pd.DataFrame({"won": np.exp(day.price - 0.2 + rng.normal(0, 0.03, len(day))), "low_won": np.exp(day.price - 0.5),
                            "origin_hhi": rng.uniform(0.2, 0.6, len(day))})
    cut = pd.Timestamp("2023-05-10")
    changed, price = auction.copy(), day.price.copy()
    changed.loc[changed.index > cut] *= 5
    price[price.index > cut] += 2
    pd.testing.assert_frame_equal(G.signals(auction, day.price).loc[:cut], G.signals(changed, price).loc[:cut])


def test_experiments_are_found_before_repeating_and_never_doubled(tmp_path):
    path = tmp_path / "experiments.jsonl"
    row = {"experiment_id": "R2-A-onion-d7-ridge", "commodity": "onion", "forecast_horizon": "d7", "model": "ridge", "feature_set": "일별 가격",
           "decision": "REJECT"}
    J.record(path, [row])
    J.record(path, [{**row, "decision": "HOLD"}])
    assert [json.loads(x)["decision"] for x in path.read_text(encoding="utf-8").splitlines()] == ["HOLD"]
    assert R.tried(path, "onion", "d7", "ridge", "일별 가격") == ["R2-A-onion-d7-ridge"]
    assert R.tried(path, "onion", "d7", "ridge", "일별 가격 + 거래량") == []


# ------------------------------------------------------------ 산지 기온과 냉해


def spring(station, year, cold=None, base=10.0):
    """세 시간마다 잰 2~4월 기온. cold는 {시각: 기온}."""
    t = pd.date_range(f"{year}-02-01", f"{year}-04-30 21:00", freq="3h")
    d = pd.DataFrame({"station": station, "time": t, "temp": base})
    for when, value in (cold or {}).items():
        d.loc[d.time == when, "temp"] = value
    return d


def test_isd_uses_korean_time_and_drops_bad_values():
    text = "DATE,TMP\n2023-04-08T21:00:00,\"-0025,1\"\n2023-04-08T21:00:00,\"-0090,1\"\n2023-04-09T00:00:00,\"+9999,9\"\n2023-04-09T03:00:00,\"+0050,3\"\n"
    d = fetch_isd.parse(text, 47136)
    assert list(d.time) == [pd.Timestamp("2023-04-09 06:00")] and list(d.temp) == [-2.5]


def test_stations_are_near_the_orchards_and_apart_from_the_far_ones():
    # (위도, 경도): NOAA 관측소 목록
    at = {47136: (36.57, 128.71), 47134: (36.63, 128.35), 47125: (37.02, 127.88), 47157: (35.67, 127.91), 47135: (36.22, 127.99),
          47137: (36.41, 128.16), 47145: (36.78, 127.12), 47119: (37.27, 126.99), 47122: (37.09, 127.03), 47158: (35.13, 126.81),
          47152: (35.56, 129.32)}
    orchards = {"apple": [(36.35, 128.70), (36.44, 129.06), (36.57, 128.73), (36.81, 128.62), (35.69, 127.91), (36.99, 127.93), (36.59, 128.19)],
                "pear": [(35.02, 126.71), (36.81, 127.11), (36.41, 128.16), (35.54, 129.31), (37.01, 127.28)]}
    for item, places in orchards.items():
        spots = np.array([at[s] for s in fetch_isd.STATIONS[item]])
        for lat, lon in places:
            km = np.hypot((spots[:, 0] - lat) * 111, (spots[:, 1] - lon) * 90)
            assert km.min() < 45  # 산지마다 45km 안에 관측소가 하나는 있다
        assert not set(fetch_isd.STATIONS[item]) & set(fetch_isd.FAR)


def test_growth_stage_sets_the_temperature_limit():
    assert list(W.limits("apple", np.array([0.1, 0.5, 0.69, 0.7, 0.9, 1.4]))) == [-7.8, -5.0, -5.0, -2.8, -2.2, -2.2]
    assert W.limits("pear", np.array([0.99]))[0] == -2.8


def test_frost_index_counts_depth_and_hours_near_bloom_only():
    # 날마다 온기가 5도씩 쌓여 필요한 온기 350은 4월 11일에 찬다
    def index(cold):
        s = W.hourly(spring(1, 2023, cold))
        return W.index_of(s, W.warmth(s), 350, "apple")

    mild, early = index({}), index({pd.Timestamp("2023-02-20 06:00"): -5.0})
    assert mild["limit"] == mild["margin"] == mild["stage"] == 0 and early["limit"] == 0
    frost = index({pd.Timestamp("2023-04-09 06:00"): -4.0})
    assert 0 < frost["limit"] < frost["margin"] and frost["bloom"] in (101, 102)
    assert index({pd.Timestamp("2023-04-09 06:00"): -6.0})["limit"] > frost["limit"]


def test_frost_change_compares_each_station_with_itself():
    t = pd.DataFrame([{"station": s, "year": y, "limit": 10.0 * s} for s in (1, 2) for y in range(2000, 2010) if s == 1 or y >= 2004])
    x = W.change(t, "limit")
    assert x.loc[2005:].abs().max() == 0  # 새 관측소가 들어와도 지수가 튀지 않는다


def test_orchard_stations_match_their_own_county(tmp_path):
    d = pd.DataFrame({"stn_Cd": ["1", "2", "3"], "stn_Name": ["장수군 장수읍", "청주시 장수로", "안성시 보개면"], "search_area": ["장수", "장수", "안성"],
                      "date": "2023-04-01", "lowst_Artmp": -1.0, "temp": 5.0})
    d.to_csv(tmp_path / "apple.csv", index=False)
    assert list(frost_orchard.load(tmp_path, "apple").stn_Cd) == ["1"]


def test_bloom_warmth_uses_only_bloom_dates_before_the_first_forecast():
    dates = pd.date_range("2018-02-01", "2018-04-30").append(pd.date_range("2019-02-01", "2019-04-30"))
    d = pd.DataFrame({"search_area": "거창", "stn_Cd": "1", "date": dates, "temp": 10.0, "lowst_Artmp": 1.0})
    bloom = pd.Series({("거창", 2018): 41.0, ("거창", 2019): 90.0})  # 2월 10일, 열흘째
    assert frost_orchard.warmth_at_bloom(d, bloom) == pytest.approx(50)


def test_frost_effect_learns_from_past_years_and_can_only_cut_output():
    def model(kind, late=0.0):
        m = kind.__new__(kind)
        m.x = pd.Series([0.0, 2.0, -1.0, 3.0, -2.0, 4.0, -3.0], range(2014, 2021))
        m.y = -0.05 * m.x
        m.y[2020] += late
        return m

    both, down = model(frost_orchard.ShortFrost), model(frost_orchard.DownFrost)
    assert both.effect(2018) == 0  # 앞선 해가 넷뿐이다
    assert both.effect(2019) == down.effect(2019) == pytest.approx(-0.2)
    assert both.effect(2020) == pytest.approx(0.15) and down.effect(2020) == 0
    assert model(frost_orchard.ShortFrost, late=9).effect(2020) == both.effect(2020)  # 그해 수확량은 보지 않는다


# ------------------------------------------------------------ 수입 원가, 부위별 시차, 등급, 상대 급등락


def test_import_factors_use_only_published_months(tmp_path, monkeypatch):
    months = pd.period_range("2010-01", "2020-12", freq="M")
    (tmp_path / "raw/fred").mkdir(parents=True)
    for name in ("EXUSEU", "EXKOUS"):
        pd.DataFrame({"observation_date": months.astype(str) + "-01", name: 1.1}).to_csv(tmp_path / f"raw/fred/{name}.csv", index=False)
    price = pd.Series(8.0, months)

    def table(last):
        rng = np.random.default_rng(0)
        raw = pd.DataFrame({"year": months.strftime("%Y.%m"), "impWgt": "100", "impDlr": [str(v) for v in rng.integers(300, 900, len(months))]})
        raw.loc[months > pd.Period(last, freq="M"), "impDlr"] = "99999"
        monkeypatch.setattr(import_cost, "load_raw", lambda *a: raw)
        return import_cost.factors(tmp_path, "beef", price)

    # 2019년 5월 가격까지 알 때 쓰는 값은 4월 통관까지만 본다
    known, changed = table("2020-12").loc["2019-05"], table("2019-04").loc["2019-05"]
    pd.testing.assert_series_equal(known, changed)


def test_cut_price_follows_the_auction_with_its_lag():
    months = pd.period_range("2019-01", "2024-12", freq="M")
    auction = pd.Series(8.5 + np.cumsum(np.random.default_rng(3).normal(0, 0.05, len(months))), months)
    price = 2 + 0.8 * auction.shift(1).bfill()
    cut = pd.Period("2024-06", freq="M")
    path = auction[cut + 1:cut + 3]
    for gap in (False, True):
        got = cut_lags.forecast(price, auction, path, 3, cut, gap)
        assert got == pytest.approx(price[cut + 3] - price[cut], abs=0.02)
    later = price.copy()
    later[cut + 1:] = 99.0
    assert cut_lags.forecast(later, auction, path, 3, cut, True) == cut_lags.forecast(price, auction, path, 3, cut, True)
    assert cut_lags.reach(price, auction)["lag1"] == pytest.approx(8.0, abs=0.2)


def test_apple_trades_are_plain_fuji_in_ten_kilo_boxes():
    t = pd.DataFrame({"name": ["[사과]미시마", "[사과]로얄부사", "[포도]거봉(후지)", "[사과]후지", "[사과]후지"], "kg": [10, 10, 10, 5, 10],
                      "price": 40000, "grade": "특(1등)", "date": pd.to_datetime(["2023-01-05"] * 4 + ["2024-10-05"])})
    assert list(apple_grade.pick(t).index) == [0]


def test_relative_shock_limit_and_lead_days(day):
    f = S.frame(day, "onion", "d7")
    cut = pd.Timestamp("2022-06-15")
    changed = day.copy()
    changed.loc[changed.index > cut, "price"] += np.random.default_rng(5).normal(0, 1, (changed.index > cut).sum())
    a, b = X.past_spread(f, 7), X.past_spread(S.frame(changed, "onion", "d7"), 7)
    seen = f.index <= cut
    np.testing.assert_allclose(a[seen], b[seen])
    # 3월 14일에 0.2 오른다. 위험도는 3월 11일부터 높다
    dates = pd.bdate_range("2021-01-01", "2022-06-30")
    price = pd.Series(np.where(dates >= "2022-03-14", 8.2, 8.0), dates)
    hit = X.extreme(price, 7, 1)
    d = pd.DataFrame({"date": dates, "k": np.where(np.isnan(hit), -1, hit >= 0.1), "limit": 0.1, "m": 0.1})
    d.loc[(d.date >= "2022-03-11") & (d.date <= "2022-03-13"), "m"] = 0.9
    d.loc[d.date < "2022-01-01", "m"] = np.linspace(0, 0.8, (d.date < "2022-01-01").sum())
    out = shock_relative.lead_days(price, d, "m", 7, 1)
    assert (out["events"], out["warned"], out["lead_mean"]) == (1, 1, 3)
