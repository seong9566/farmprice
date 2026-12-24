"""4차 연구 코드의 시험: 미래 값 유출, 공식 집계, 월보 표 읽기, 판정, 실전 기록과 채점, 지난 기록 보존."""

import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("holidays")
ROOT = Path(__file__).parents[1]
for folder in ("scripts/research/r3", "scripts/research/r2", "scripts/research", "scripts/research/r4"):
    sys.path.insert(0, str(ROOT / folder))
import judge4 as J  # noqa: E402
import live as L3  # noqa: E402
import live4 as L  # noqa: E402
import monthly4 as M4  # noqa: E402
import now as N  # noqa: E402
import official as O  # noqa: E402
import periods as P  # noqa: E402
import revision as R  # noqa: E402
import short as SH  # noqa: E402
import uncertainty as U  # noqa: E402

CUT = pd.Timestamp("2019-06-14")


def walk_price(seed=0, start="2010-01-01", end="2021-12-31"):
    day = pd.bdate_range(start, end)
    return pd.Series(1000 * np.exp(np.random.default_rng(seed).normal(0, 0.01, len(day)).cumsum()), day)


def shaken(s, when=CUT):
    """when 다음 날부터 값을 크게 바꾼다."""
    out = s.copy()
    out[out.index > when] *= 3
    return out


# ------------------------------------------------------------ 유출

def test_nowcast_does_not_move_when_later_prices_change():
    s = walk_price()
    made = []
    for p in (s, shaken(s)):
        m = N.moves(p)
        made.append(m.join(N.learned(m, np.log(p).to_numpy(), first=2015, last=2019)).drop(columns=["rest", "y"])[:CUT])
    pd.testing.assert_frame_equal(*made)
    assert made[0].ridge.notna().sum() > 500


def test_short_term_features_do_not_move_when_later_prices_change():
    s = walk_price()
    made = []
    for p in (s, shaken(s)):
        log = np.log(p)
        d = pd.DataFrame({"price": log, "mid": log - 0.1, "seoul": log + 0.02, "spread": 0.05})
        city = pd.DataFrame({c: log + i / 100 for i, c in enumerate(O.CITIES)})
        truth = np.log(p.groupby(p.index.to_period("M")).mean())
        for target in ("d7", "avg30", "next_calendar_month", "month_3"):
            made.append(SH.frame(d, city, truth, "onion", target).drop(columns=["y"])[:CUT])
    for a, b in zip(made[:4], made[4:]):
        pd.testing.assert_frame_equal(a, b)


def test_stack_weights_use_only_known_answers():
    rng, day = np.random.default_rng(0), pd.bdate_range("2013-01-01", "2019-12-31")
    g = pd.DataFrame({"date": day, "now": 7.0, "actual": 7 + rng.normal(0, 0.1, len(day)), "goal": day.to_period("M").astype(str)})
    for i, name in enumerate(("a", "b", "c")):
        g[name] = 7 + (g.actual - 7) * (0.3 * i) + rng.normal(0, 0.05, len(day))
    late = g.assign(actual=np.where(g.date >= "2018-12-01", 9.0, g.actual))
    (one, w1), (two, w2) = SH.stack(g, ["a", "b", "c"], "next_calendar_month"), SH.stack(late, ["a", "b", "c"], "next_calendar_month")
    before = (g.date.dt.year <= 2018).to_numpy()
    np.testing.assert_allclose(one[before], two[before])
    assert w1[-2] == w2[-2] and all(abs(sum(v for k, v in w.items() if k != "year") - 1) < 0.01 for w in w1)
    assert all(min(v for k, v in w.items() if k != "year") >= 0 for w in w1)


def monthly_rows(seed=0):
    rng, rows = np.random.default_rng(seed), []
    for s in M4.SERIES:
        for cut in pd.period_range("2008-01", "2019-12", freq="M"):
            for h in (1, 2, 3, 6):
                rows.append({"series": s, "cut": cut, "month": cut + h, "h": h, "actual": 7 + rng.normal(0, 0.1), "oper": 7.0})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("how", ["ridge", "l1", "weighted"])
def test_monthly_models_learn_only_from_months_already_published(how):
    d = monthly_rows()
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(len(d), 3)), columns=list("abc"), index=d.index)
    late = d.assign(actual=np.where(d.month > pd.Period("2017-11", "M"), 20.0, d.actual))
    a, b = (M4.learned(t, x, t.oper.to_numpy(), how) for t in (d, late))
    known = M4.fold(pd.PeriodIndex(d.cut)) <= 2018
    np.testing.assert_allclose(a[known], b[known])
    assert not np.allclose(a[~known], b[~known])


def test_uncertainty_uses_only_errors_already_known():
    day = pd.bdate_range("2012-01-02", "2019-12-31")
    rng = np.random.default_rng(0)
    g = pd.DataFrame({"item": "onion", "target": "d30", "date": day, "goal": day.to_period("M").astype(str), "refresh": True, "now": 7.0, "bucket": 0,
                      "vol30": 0.02, "actual": 7 + rng.normal(0, 0.1, len(day)), "stack": 7.0})
    late = g.assign(actual=np.where(g.date >= "2018-12-15", 9.0, g.actual))
    a, b = (U.walk(t, "stack", "d30").query("date < '2018-12-31'").drop(columns="actual") for t in (g, late))
    pd.testing.assert_frame_equal(a, b)
    q = a[a.interval == "empirical"]
    assert (q.p10 < q.p50).all() and (q.p50 < q.p90).all()
    np.testing.assert_allclose(q[["probability_up", "probability_flat", "probability_down"]].sum(axis=1), 1)
    pd.testing.assert_frame_equal(U.season_rates(g, "d30")[g.date < "2018-12-15"], U.season_rates(late, "d30")[g.date < "2018-12-15"])


def test_production_forecast_is_used_only_after_its_release():
    d = pd.DataFrame({"kind": "garlic", "crop_year": 2024, "published_at": ["2024-04-10", "2024-05-07"], "production_t": [308_000, 305_000], "revision": [np.nan, -0.01]})
    assert R.known(d, "garlic", 2024, pd.Period("2024-02", "M")) is None  # 3월 5일에는 아직 없다
    assert R.known(d, "garlic", 2024, pd.Period("2024-04", "M")) is None or R.known(d, "garlic", 2024, pd.Period("2024-04", "M")).production_t == 308_000
    assert R.known(d, "garlic", 2024, pd.Period("2024-05", "M")).production_t == 305_000


# ------------------------------------------------------------ 자료 읽기

def test_report_table_ignores_import_volumes():
    text = "수입동향202411,4306,95718,387끝 중만생종양파생산량202415,8586,7311,067,374202315,0306,685"
    assert R.read_table(text, 2024) == {"onion_main": (15858.0, 6731.0)}
    assert R.read_table("201623,0001,398~1,441321.5~331.4", 2016)["garlic"] == (23000.0, 1419.5)  # 천 톤으로 적힌 해


def test_whole_onion_table_is_not_added_to_early_onion():
    assert R.read_table("2016년산양파생산량추정201619,8916,3751,268.0", 2016) == {"onion_total": (19891.0, 6375.0)}
    d = pd.DataFrame({"kind": ["onion_early", "onion_main", "onion_total"], "crop_year": 2016, "published_at": ["2016-05-02", "2016-05-02", "2016-06-01"],
                      "production_t": [177_667, 1_146_058, 1_268_051], "revision": np.nan})
    total = lambda cut: round(np.exp(R.production(d, None, "onion", 2016, pd.Period(cut, "M"))[0]))  # noqa: E731
    assert total("2016-04") == 177_667 + 1_146_058 and total("2016-05") == 1_268_051


def test_second_crop_on_the_same_line_also_needs_its_production():
    assert "onion_main" not in R.read_table("자료202411,4306,957180,00015,0007,000 다음", 2024)
    assert R.read_table("20252,9826,911206,09815,2216,7471,026,90020242,9", 2025)["onion_main"] == (15221.0, 6747.0)


def test_official_average_is_city_mean_of_daily_means():
    raw = pd.DataFrame([("20240102", c, "양파", 1000 + 10 * i) for i, c in enumerate(O.CITIES)] + [("20240103", c, "양파", 1100 + 10 * i) for i, c in enumerate(O.CITIES)],
                       columns=["exmn_ymd", "sgg_cd", "vrty_nm", "exmn_dd_avg_prc"]).assign(se_nm="중도매", grd_nm="상품", unit="kg", unit_sz=1)
    s = O.index_of(O.daily_by_city(raw, ("양파",)))
    assert s.tolist() == [1020, 1120]


def test_days_left_skips_holidays_known_in_advance():
    assert O.days_left(pd.Timestamp("2026-12-24")) == 4  # 28~31일. 성탄절은 쉰다
    assert O.days_left(pd.Timestamp("2026-12-31")) == 0


# ------------------------------------------------------------ 판정

def test_a_candidate_must_beat_every_baseline():
    day = pd.bdate_range("2013-01-01", "2026-06-30")
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"date": day, "goal": day.to_period("M").astype(str), "actual": 7 + rng.normal(0, 0.05, len(day))})
    d["weak"], d["strong"], d["new"] = 7 + rng.normal(0, 0.2, len(day)), d.actual + rng.normal(0, 0.01, len(day)), d.actual + rng.normal(0, 0.03, len(day))
    assert set(J.judge(d, ["new"], ["weak"], "new", 1).decision) == {"HISTORICALLY_RECHECKED"}
    assert set(J.judge(d, ["new"], ["weak", "strong"], "new", 1).decision) == {"REJECTED"}
    assert set(J.judge(d, ["new"], ["weak"], None, 1).decision) == {"EXPERIMENTAL"}  # 보조는 통과할 수 없다


def test_bh_and_holm_never_lower_p_values():
    p = {"a": 0.01, "b": 0.02, "c": 0.5}
    for f in (J.bh, J.holm):
        assert all(f(p)[k] >= v for k, v in p.items())


# ------------------------------------------------------------ 실전 기록

ISSUED = datetime(2026, 12, 24, 9, tzinfo=timezone.utc)


def forecast(target="next_calendar_month", model="stack", definition="official_month", item="onion", issued=ISSUED, origin=date(2026, 12, 22)):
    return L.make(item, target, model, origin, P.target_period(origin, target), definition, origin, issued, np.log(1500), np.log(1400),
                  {"p10": np.log(1300), "p50": np.log(1490), "p90": np.log(1700), "probability_up": 0.6, "probability_flat": 0.3, "probability_down": 0.1}, "test")


def test_forecast_has_every_field_and_is_refused_when_late():
    assert set(forecast()) | {"prev_hash", "row_hash"} == set(L.FIELDS)
    with pytest.raises(ValueError):
        forecast(issued=datetime(2027, 2, 1, tzinfo=timezone.utc))  # 1월이 끝난 뒤
    with pytest.raises(ValueError):
        forecast(issued=datetime(2026, 12, 20, tzinfo=timezone.utc))  # 자료가 나오기 전


def run_score(row, now, monthly=(), daily=None, old=()):
    m = pd.Series({pd.Period(k, "M"): np.log(v) for k, v in dict(monthly).items()}, dtype=float)
    d = {"onion": daily if daily is not None else pd.Series(dtype=float)}
    return L.score([{**row, "source": "R4"}], list(old), {"R4": d, "R3": d}, {"onion": m}, now)


def test_score_waits_for_the_release_and_for_the_official_value():
    row = forecast()
    early, late = datetime(2027, 2, 1, tzinfo=timezone.utc), datetime(2027, 2, 5, tzinfo=timezone.utc)
    assert run_score(row, early, {"2027-01": 1600})[0] == []  # 값이 있어도 공개일 전이면 채점하지 않는다
    new, waiting = run_score(row, late, {"2026-12": 1500})
    assert new == [] and waiting[0]["why"] == "공식 월평균이 아직 없음"
    new, _ = run_score(row, late, {"2027-01": 1600})
    assert new[0]["actual_price"] == 1600 and new[0]["ape_pct"] == 6.25 and new[0]["direction_hit"] and new[0]["inside_80"]


def test_daily_target_needs_the_whole_period():
    row, day = forecast("next_7day_average", definition="daily_mean"), pd.bdate_range("2026-12-01", "2026-12-28")
    now = datetime(2027, 1, 10, tzinfo=timezone.utc)
    assert run_score(row, now, daily=pd.Series(np.log(1500), day))[0] == []
    assert run_score(row, now, daily=pd.Series(np.log(1500), pd.bdate_range("2026-12-01", "2026-12-31")))[0][0]["ape_pct"] == 0


def test_revised_truth_adds_a_row_and_keeps_the_old_one(tmp_path):
    row, now, path = forecast(), datetime(2027, 2, 5, tzinfo=timezone.utc), tmp_path / "scores.jsonl"
    L.append(path, run_score(row, now, {"2027-01": 1600})[0])
    assert run_score(row, now, {"2027-01": 1600}, old=L3.read(path))[0] == []  # 같은 값이면 다시 쓰지 않는다
    L.append(path, run_score(row, now, {"2027-01": 1650}, old=L3.read(path))[0])
    s = L3.read(path)
    assert [x["revision"] for x in s] == [0, 1] and s[1]["revised_from"] == 1600 and s[0]["actual_price"] == 1600


def test_history_is_append_only(tmp_path):
    path = tmp_path / "forecasts.jsonl"
    assert L.append(path, [forecast()]) == 1 and L.append(path, [forecast()]) == 0
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("1500.0", "1501.0"), encoding="utf-8")
    with pytest.raises(ValueError):
        L.append(path, [forecast(model="last")])


def test_cut_tail_and_rebuilt_chain_are_detected(tmp_path):
    path = tmp_path / "forecasts.jsonl"
    L.append(path, [forecast(), forecast(model="last"), forecast(model="oper")])
    L.seal(tmp_path)
    L.check(tmp_path)
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:2]), encoding="utf-8")
    with pytest.raises(ValueError):
        L.check(tmp_path)  # 끝 줄을 지움
    path.unlink()
    L.append(path, [forecast(), forecast(model="last"), forecast(model="gate")])
    with pytest.raises(ValueError):
        L.check(tmp_path)  # 사슬을 통째로 다시 계산


def test_long_holiday_target_is_closed_not_waited_for():
    row = forecast("target_day_7", definition="daily_mean")
    price = pd.Series(np.log(1500), pd.DatetimeIndex(["2026-12-28", "2027-01-05"]))
    new, waiting = run_score(row, datetime(2027, 1, 10, tzinfo=timezone.utc), daily=price)
    assert new == [] and waiting[0]["why"] == L.NO_SURVEY
    closed = frozenset(w["forecast_id"] for w in waiting)
    assert not L.missing([{**row, "source": "R4"}], [], {}, date(2027, 3, 1), closed)


def write_tables(out, last):
    """마지막 조사일이 품목마다 다른 작은 결과표."""
    now = pd.DataFrame([{"item": i, "date": d["any"], "now": 7.0, "oper": 7.0, "now_ridge": 7.1, "m_last": 7.0} for i, d in last.items()])
    short = pd.DataFrame([{"item": i, "target": t, "date": d["main"], "now": 7.0, "oper": 7.0, "last": 7.0, "stack": 7.1} for i, d in last.items() for t in ("next_calendar_month", "d7")])
    now.to_parquet(out / "now.parquet"), short.to_parquet(out / "short.parquet")
    pd.DataFrame({"item": ["onion"], "target": ["d7"], "method": ["stack"], "interval": ["empirical"], "date": [last["onion"]["main"]], "p10": 6.9, "p50": 7.0, "p90": 7.2}
                 ).to_parquet(out / "uncertainty.parquet")


def test_snapshot_keeps_going_when_one_fruit_is_out_of_season(tmp_path):
    day, old = pd.Timestamp("2026-09-10"), pd.Timestamp("2026-08-07")
    last = {"onion": {"any": day, "main": day}, "apple": {"any": day, "main": old}}
    write_tables(tmp_path, last)
    rows = L.daily_rows(tmp_path, last, datetime(2026, 9, 10, 9, tzinfo=timezone.utc), "test")
    assert {(r["commodity"], r["target"]) for r in rows} == {("onion", "current_month"), ("onion", "next_calendar_month"), ("onion", "target_day_7"), ("apple", "current_month")}
    assert L.daily_rows(tmp_path, last, datetime(2026, 9, 20, 9, tzinfo=timezone.utc), "test") == []  # 뒤늦게 채워 넣지 않는다
    with pytest.raises(ValueError):
        L.daily_rows(tmp_path, {**last, "onion": {"any": day + pd.Timedelta(days=1), "main": day}}, ISSUED, "test")


def test_stale_monthly_table_is_refused(tmp_path):
    pd.DataFrame({"series": ["onion"], "cut": ["2026-11"], "month": ["2027-03"], "h": [4], "actual": [np.nan], "oper": [7.0], "last": [7.0]}).to_parquet(tmp_path / "base_monthly.parquet")
    with pytest.raises(ValueError):
        L.monthly_rows(tmp_path, pd.Period("2027-01", "M"), datetime(2027, 2, 20, tzinfo=timezone.utc), "test")
    with pytest.raises(ValueError):
        L.monthly_rows(tmp_path, pd.Period("2026-11", "M"), datetime(2027, 2, 20, tzinfo=timezone.utc), "test")


def test_missing_days_and_overdue_scores_are_reported():
    row = {**forecast(), "source": "R4"}
    days = {"onion": pd.bdate_range("2026-12-22", "2026-12-28")}
    assert any("남기지 않은 날 4일" in w for w in L.missing([row], [], days, date(2026, 12, 29)))
    assert any("채점되지 않은 예측 1건" in w for w in L.missing([row], [], days, date(2027, 3, 1)))


def test_degraded_model_is_flagged():
    rows = [{**forecast(origin=d.date(), issued=datetime(2026, 12, 24, tzinfo=timezone.utc)), "source": "R4"} for d in pd.bdate_range("2026-12-08", "2026-12-22")]
    scores = [{"forecast_id": r["forecast_id"], "revision": 0, "ape_pct": 30.0, "direction_hit": False, "inside_80": False} for r in rows]
    t = L.performance(rows, scores, {"onion:next_calendar_month:stack": 8.0})
    assert t.warning.iloc[0].startswith("DEGRADED")


def test_round3_forecasts_are_untouched_and_readable():
    path = ROOT / "docs/research/round3/live/forecasts.jsonl"
    rows = L3.read(path)
    L3.verify(rows)
    assert len(rows) == 68
    assert hashlib.sha256(path.read_bytes()).hexdigest() == R3_SHA
    assert all(L.adapt(r, "R3")["commodity"] in L.NAMES for r in rows)


R3_SHA = "48fa152e54333603cc56f00a0754640e5e59c9014e101c2c319c43222c3805d6"


# ------------------------------------------------------------ 기록

def test_experiment_ids_are_unique_and_do_not_reuse_older_rounds():
    path = ROOT / "docs/research/round4/experiments_r4.jsonl"
    if not path.exists():
        pytest.skip("기록 전")
    ids = [json.loads(x)["experiment_id"] for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(ids) == len(set(ids))
    for old in ("experiments.jsonl", "round2/experiments.jsonl", "round3/experiments_r3.jsonl"):
        assert not set(ids) & {r["experiment_id"] for r in L3.read(ROOT / "docs/research" / old)}


def test_round4_did_not_change_the_production_model():
    """4차의 커밋(3차 끝 뒤부터 4차 끝까지)만 본다. 그 뒤의 운영 변경과 자동 갱신은 4차가 한 일이 아니다."""
    first, last = "4f6f9674e00eb90858a3bd305a4c7af020df394a", "8715dd48b294492e8956aa13caca72c8ec377cc7"
    for commit in (first, last):
        if subprocess.run(["git", "cat-file", "-e", commit], cwd=ROOT, capture_output=True, check=False).returncode:
            pytest.skip("4차의 처음과 끝 커밋이 없는 얕은 복제본")
    changed = subprocess.run(["git", "diff", "--name-only", first, last, "--", "src", "web", "docs/research/round3", "docs/research/round2"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    assert changed == ""
