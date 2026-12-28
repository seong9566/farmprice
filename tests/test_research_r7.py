"""7차 연구 코드: 배우는 줄의 시점, 결합 무게, 기반 모델 경로의 날짜 맞춤, 범위·확률, 판정 규칙."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "scripts/research/r7")]
pytest.importorskip("scipy")
model7 = pytest.importorskip("model7")
import score7
import unc7

FIRST, LAST = "ab3d890", "07cd7f0"  # 7차의 첫 커밋(계획서)과 보고서 커밋. 그 뒤의 운영 변경은 7차가 한 일이 아니다


def daily(n=1500, seed=0, shift_after=None):
    """작은 일 단위 표. shift_after 뒤에 알려지는 정답을 크게 바꾼다."""
    rng = np.random.default_rng(seed)
    date = pd.bdate_range("2016-01-04", periods=n)
    x = rng.normal(0, 1, (n, 3))
    y = 0.02 * x[:, 0] + rng.normal(0, 0.01, n)
    known = date + pd.Timedelta(days=9)
    if shift_after is not None:
        y = y + np.where(known >= shift_after, 5.0, 0.0)
    return pd.Series(date), pd.Series(known), x, y


def test_ridge_learns_only_from_answers_known_before_the_month():
    cut = pd.Timestamp("2019-06-01")
    a = model7.walk_ridge(*daily(), np.ones(1500, bool), first="2017-01")
    b = model7.walk_ridge(*daily(shift_after=cut), np.ones(1500, bool), first="2017-01")
    date = daily()[0]
    before = (date < cut + pd.offsets.MonthBegin(1)).to_numpy()  # 6월 예측은 6월 1일까지 알려진 정답만 쓴다
    assert np.isfinite(a[before]).sum() > 500
    assert np.array_equal(a[before], b[before], equal_nan=True)
    assert not np.allclose(a[~before], b[~before], equal_nan=True)


def test_trees_learn_only_from_answers_known_before_the_year():
    pytest.importorskip("lightgbm")
    cut = pd.Timestamp("2019-06-01")
    run = lambda shift: model7.walk_trees(*(d := daily(shift_after=shift))[:2], pd.DataFrame(d[2], columns=["a", "b", "c"]).assign(code=0), d[3], np.zeros(1500, int), np.ones(1500, bool), first="2017")
    a, b = run(None), run(cut)
    before = (daily()[0] < "2020-01-01").to_numpy()
    assert np.isfinite(a[before]).sum() > 500
    assert np.array_equal(a[before], b[before], equal_nan=True)


def experts(shift_after=None):
    date, known, _, y = daily(shift_after=shift_after)
    rng = np.random.default_rng(1)
    clean = daily()[3]
    return pd.DataFrame({"date": date, "known": known, "actual": y, "now": 0.0, "good": clean + rng.normal(0, 0.002, len(y)), "bad": rng.normal(0, 0.05, len(y)), "flat": 0.0})


def test_stack_weights_ignore_unpublished_answers_and_sum_to_one():
    cut = pd.Timestamp("2019-06-01")
    a, log = model7.stack(experts(), ["good", "bad", "flat"], "now", "date")
    b, _ = model7.stack(experts(cut), ["good", "bad", "flat"], "now", "date")
    before = (experts().date < cut + pd.offsets.MonthBegin(1)).to_numpy()
    assert np.array_equal(a[before], b[before], equal_nan=True) and not np.allclose(a[~before], b[~before], equal_nan=True)
    last = log[-1]
    assert last["good"] + last["bad"] + last["flat"] == pytest.approx(1, abs=2e-3)
    assert last["good"] > 0.6 and min(last["bad"], last["flat"]) >= 1 / 6 - 1e-3  # 절반은 같은 무게로 당긴다
    first = log[0]
    assert first["rows"] < model7.MIN_ROWS and first["good"] == pytest.approx(1 / 3, abs=1e-3)  # 이력이 모자라면 같은 무게


def test_stack_needs_enough_goal_months():
    g = experts().assign(goal=lambda t: (t.date.dt.year // 10).astype(str))  # 목표 달이 하나뿐
    _, log = model7.stack(g, ["good", "bad"], "now", "date", least_goals=24)
    assert all(r["good"] == pytest.approx(0.5) for r in log)


def paths():
    idx = pd.MultiIndex.from_tuples([("pork", "2026-12-18"), ("pork", "2026-12-21")], names=["item", "date"])  # 금요일, 월요일
    return pd.DataFrame(np.tile(np.arange(1, 65) / 100, (2, 1)), index=idx, columns=[f"c{j}" for j in range(1, 65)])


def test_foundation_path_is_read_at_the_target_business_day():
    date = pd.Series(pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-22"]))
    d7 = model7.fm_day(paths(), "pork", date, "d7")
    assert d7[0] == pytest.approx(0.05) and d7[1] == pytest.approx(0.05) and np.isnan(d7[2])  # 영업일 다섯 걸음, 경로가 없는 날은 빈 값
    d30 = model7.fm_day(paths(), "pork", date[:1], "d30")  # 12/18 + 30일 = 1/17(일) → 1/18(월), 영업일 21걸음
    assert d30[0] == pytest.approx(0.21)
    avg7 = model7.fm_day(paths(), "pork", date[:1], "avg7")
    assert avg7[0] == pytest.approx(np.log(np.exp(np.arange(1, 6) / 100).mean()))


def test_foundation_month_needs_ten_covered_days():
    date = pd.Series(pd.to_datetime(["2026-12-18"]))
    jan = model7.fm_month(paths(), "pork", date, pd.Series(["2027-01"]))  # 1월의 영업일은 12/18에서 10~30걸음
    assert jan[0] == pytest.approx(np.log(np.exp(np.arange(10, 31) / 100).mean()))
    assert np.isnan(model7.fm_month(paths(), "pork", date, pd.Series(["2027-04"]))[0])


def band_table(shift_after=None):
    rng = np.random.default_rng(2)
    date = pd.bdate_range("2016-01-04", periods=1600)
    known = date + pd.Timedelta(days=9)
    e = rng.normal(0, 0.03, len(date))
    if shift_after is not None:
        e = e + np.where(known >= shift_after, 1.0, 0.0)
    return pd.DataFrame({"item": "pork", "date": date, "known": known, "pred": 8.0, "ref": 8.0, "actual": 8.0 + e, "bucket": 0})


def test_bands_use_only_published_errors_and_cover_about_right():
    cut = pd.Timestamp("2020-06-01")
    a, b = unc7.cell((band_table(), "date")), unc7.cell((band_table(cut), "date"))
    before = (a.date < cut + pd.offsets.MonthBegin(1)).to_numpy()
    for c in ("lo80", "hi80", "p_up", "p_spike", "r7_low", "b_up"):
        assert np.array_equal(a[c].to_numpy()[before], b[c].to_numpy()[before], equal_nan=True), c
    q = a.dropna(subset=["lo80"])
    assert 0.74 < ((q.actual >= q.lo80) & (q.actual <= q.hi80)).mean() < 0.86
    assert np.allclose(q.p_up + q.p_flat + q.p_down, 1) and (q.lo50 >= q.lo80).all() and (q.lo80 >= q.lo90).all()
    assert np.allclose(q.r7_low, q.pred - q.sigma**2) and (q.sigma > 0.02).all()


def test_interval_score_and_auc_by_hand():
    s = unc7.interval_score(pd.Series([0.0, 0.0]), pd.Series([0.1, 0.1]), pd.Series([0.05, 0.2]), 0.2)
    assert s.tolist() == pytest.approx([10.0, 10.0 + 100 * 10 * 0.1])
    hit = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1.0])
    assert unc7.auc(np.arange(10.0), hit) == 1.0 and unc7.auc(-np.arange(10.0), hit) == 0.0


def test_holm_and_block_interval():
    h = score7.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert h == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    block = np.repeat(np.arange(20), 5)
    low, high = score7.block_ci(block, np.full(100, -1.0))
    assert low == high == -1.0
    assert np.isnan(score7.block_ci(block[:20], np.ones(20))[0])  # 블록 여섯 개 미만


def verdict_table(mine: float, rival: float):
    months = pd.period_range("2022-01", "2025-12", freq="M").astype(str)
    q = pd.DataFrame({"block": np.repeat(months, 4), "actual": 0.0})
    return q.assign(period="head", base=0.10, S_last=rival, r7_stack=mine)


@pytest.mark.parametrize(("mine", "rival", "want"), [(0.05, 0.08, "CONFIRMED"), (0.0795, 0.08, "TIE"), (0.09, 0.08, "WORSE"), (0.097, 0.099, "BETTER_NOT_SIG")])
def test_verdict_rules(mine, rival, want):
    # 마지막 경우: 최고 후보보다 낫지만 운영보다 5% 넘게 좋지 않다
    v = score7.verdict(verdict_table(mine, rival), "base", ["S_last", "base"], "pork", "NM", "all", True)
    assert v["decision"] == want and v["best_rival"] == "S_last"


def test_period_split_uses_the_fixed_head_window():
    block = pd.Series(["2016-12", "2017-01", "2021-12", "2022-01", "2023-03", "2023-04", "2026-11", "2026-12"])
    assert score7.period_of("pork", block).tolist() == ["", "other", "other", "head", "head", "head", "head", ""]
    assert score7.period_of("beef", block).tolist() == ["", "other", "other", "", "", "head", "head", ""]


def test_operating_code_and_earlier_rounds_are_untouched():
    """7차는 운영 코드, 웹, 1~6차 기록을 바꾸지 않는다. 차수의 처음과 끝 커밋끼리 견준다."""
    if subprocess.run(["git", "cat-file", "-e", FIRST], cwd=ROOT, capture_output=True, check=False).returncode:
        pytest.skip("얕은 복제라 첫 커밋이 없음")
    paths = ["src", "web", "RESEARCH_MISSION.md", "RESEARCH_MISSION_R2.md", *(f"docs/research/round{r}" for r in range(2, 7)), *(f"scripts/research/r{r}" for r in range(2, 7))]
    changed = subprocess.run(["git", "diff", "--name-only", FIRST, LAST, "--", *paths], cwd=ROOT, capture_output=True, text=True, check=False).stdout.split()
    assert changed == []


def card(day="2026-12-22"):
    block = lambda price, **kw: {"예상 가격": price, "80% 범위": [price * 0.9, price * 1.1], "확률(%)": {"상승": 10, "보합": 50, "하락": 40}, "급등 가능성(%)": 1, "급락 가능성(%)": 2, **kw}
    return {"pork": {"품목": "돼지", "기준일": day, "1 현재 가격": 5600.0, "2~9 단기 예측": {"7일 뒤": block(5500.0, 목표일="2026-12-29"), "앞 7일 평균": block(5550.0, 목표일="2026-12-29")},
                     "2~9 월 예측": {"다음 달 월평균": block(5200.0, **{"목표 달": "2027-01", "운영 화면의 예측": 5000.0})}}}


def test_live_records_only_pure_future_and_scores_after_publication():
    live7 = pytest.importorskip("live7")
    at = lambda text: __import__("datetime").datetime.fromisoformat(text).replace(tzinfo=live7.KST)
    assert live7.build(card(), at("2026-12-22T23:00"), "v" * 12, [])[0] == []  # 자료 공개 전
    rows, _ = live7.build(card(), at("2026-12-28T10:00"), "v" * 12, [])
    assert {r["target_name"] for r in rows} == {"D7", "M+1"}  # 앞 7일 평균은 이미 시작한 기간이라 적지 않는다
    late, refused = live7.build(card(), at("2026-12-29T10:00"), "v" * 12, [])
    assert {r["target_name"] for r in late} == {"M+1"} and any("이미 시작" in x for x in refused)
    again, refused = live7.build(card(), at("2026-12-28T11:00"), "v" * 12, rows)
    assert again == [] and all("묵은 입력" in x for x in refused)
    monthly = {"pork": pd.Series({pd.Period("2027-01", freq="M"): np.log(5000.0)})}
    daily = {"pork": pd.Series([np.log(5400.0)], index=pd.to_datetime(["2026-12-30"]))}
    assert live7.evaluate(rows, monthly, daily, at("2027-01-01T00:00"), [])[0] == []
    done, _ = live7.evaluate(rows, monthly, daily, at("2027-02-03T00:00"), [])
    by = {r["forecast_id"].split(":")[3]: r for r in done}
    assert by["M+1"]["ape"] == 4.0 and by["M+1"]["ape_operating"] == 0.0 and by["M+1"]["inside_80"]
    assert by["D7"]["actual_price"] == 5400.0 and by["D7"]["ape"] == pytest.approx(1.852, abs=1e-3)  # 12/29에 거래가 없으면 사흘 안의 다음 거래일
