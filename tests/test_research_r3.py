"""3차 연구 코드의 시험: 기간 정의, 방향, 유출, 중복 정제, 판정 규칙, 실험 기록, 실전 이력, 범위, 재고 흐름, 거래자료, 운영 모델 보존."""

import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
ROOT = Path(__file__).parents[1]
for folder in ("scripts/research/r3", "scripts/research/r2", "scripts/research"):
    sys.path.insert(0, str(ROOT / folder))
import dataquality as Q  # noqa: E402
import direction_value as DV  # noqa: E402
import intervals as PI  # noqa: E402
import judge3 as J3  # noqa: E402
import live as LV  # noqa: E402
import monthly_mix as M  # noqa: E402
import operational as O  # noqa: E402
import periods as P  # noqa: E402
import purchase_r3 as B  # noqa: E402
import registry as R  # noqa: E402
import stock_r3 as ST  # noqa: E402
import yearahead_r3 as Y  # noqa: E402


def days(start="2024-01-01", end="2024-12-31"):
    return pd.bdate_range(start, end)


# ------------------------------------------------------------ 기간과 방향

def test_month_targets_follow_the_calendar_not_the_last_published_month():
    origin = date(2026, 12, 24)
    assert (P.target_period(origin, "current_month").start, P.target_period(origin, "current_month").end) == (date(2026, 12, 1), date(2026, 12, 31))
    assert P.target_period(origin, "next_calendar_month").start == date(2027, 1, 1)
    # 12월 24일에 11월 평균까지 알면 1월은 다음 달이면서 모델 단계로는 2다
    assert P.model_step(pd.Period("2026-11", "M"), origin, "next_calendar_month") == 2
    assert P.user_term(pd.Period("2026-11", "M"), origin, 1) == "current_month"
    assert P.user_term(pd.Period("2026-11", "M"), origin, 2) == "next_calendar_month"


def test_day_and_average_targets_and_availability():
    origin = date(2026, 12, 24)
    seven = P.target_period(origin, "target_day_7")
    assert seven.start == seven.end == date(2026, 12, 31) and seven.actual_available_at > seven.end
    week = P.target_period(origin, "next_7day_average")
    assert (week.start, week.end, week.days) == (date(2026, 12, 25), date(2026, 12, 31), 7)
    month = P.target_period(origin, "current_month")
    assert month.actual_available_at > month.end  # 달이 끝나기 전에는 정답이 없다
    with pytest.raises(ValueError):
        P.target_period(origin, "month_99")


def test_direction_treats_no_change_as_flat_not_as_a_miss():
    assert P.direction(0.0) == "flat"
    assert P.direction(np.log(1.029)) == "flat" and P.direction(np.log(1.031)) == "up" and P.direction(-0.05) == "down"
    assert list(DV.split([0.0, 0.2, -0.2])) == [1, 2, 0]


def test_seasonal_direction_rule_uses_only_resolved_past():
    """가짜 자료: 뒤의 해에만 오르는 달이 있어도 앞의 해 예측의 계절 규칙은 바뀌지 않는다."""
    rows = []
    for year in range(2014, 2020):
        for month in range(1, 13):
            cut = pd.Period(f"{year}-{month:02d}", "M")
            up = 0.2 if year >= 2018 else -0.2
            rows.append({"month": str(cut + 1), "cut": str(cut), "h": 1, "year": (cut + 1).year, "base": 1.0, "now": 1.0, "actual": 1.0 + up})
    t = DV.table(pd.DataFrame(rows))
    early = t[t.goal < pd.Period("2018-02", "M")]
    assert (early.season_rule[early.season_rule >= 0] == 0).all()  # 2018년 전에는 오른 적이 없다


# ------------------------------------------------------------ 유출

def test_month_to_date_uses_only_days_up_to_the_origin():
    idx = days()
    price = pd.Series(np.log(np.linspace(1000, 2000, len(idx))), index=idx)
    full = M.month_to_date(price)
    cut = idx[100]
    part = M.month_to_date(price[:cut])
    assert np.isclose(part.mtd.iloc[-1], full.mtd[cut])  # 뒤의 가격을 지워도 값이 같다
    changed = price.copy()
    changed[idx[101]:] += 1.0
    assert np.isclose(M.month_to_date(changed).mtd[cut], full.mtd[cut])


def test_month_to_date_equals_the_month_average_on_the_last_day():
    idx = days()
    price = pd.Series(np.log(1000 + 50 * np.sin(np.arange(len(idx)))), index=idx)
    mtd, actual = M.month_to_date(price), np.log(np.exp(price).groupby(idx.to_period("M")).mean())
    last = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max()
    assert np.allclose(mtd.mtd[last.to_numpy()].to_numpy(), actual.to_numpy())


def test_monthly_target_is_empty_for_unfinished_months_and_training_waits_for_the_answer():
    idx = days("2024-01-01", "2024-06-14")
    price = pd.Series(np.log(1000.0), index=idx)
    assert pd.Period("2024-06", "M") not in M.monthly(price).index
    end = M.target_end(pd.DatetimeIndex(["2024-01-15"]), "month_2")
    assert end[0] == pd.Timestamp("2024-03-31")


def test_operational_value_on_a_day_never_uses_a_later_refresh():
    t = pd.DataFrame({"item": "onion", "month": pd.Period("2024-05", "M"), "on": [0, 8, 15, 22, 28], "k": 1, "oper": [1.0, 2.0, 3.0, 4.0, 5.0], "shown": True})
    got = O.by_date(t, "onion", 1, pd.DatetimeIndex(["2024-05-03", "2024-05-08", "2024-05-14", "2024-05-31"]))
    assert list(got.oper) == [1.0, 2.0, 2.0, 5.0] and list(got.on) == [0, 8, 8, 28]


def test_refresh_days_are_the_first_survey_day_on_or_after_each_reference_day():
    idx = days("2024-06-01", "2024-06-30")
    picked = idx[M.refresh_days(idx)]
    assert [d.day for d in picked] == [10, 17, 24, 28]  # 6월 8·15·22일은 주말이다


# ------------------------------------------------------------ 정산정보 중복

def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def trade(day: str, n: int, kg: float = 100.0, won: float = 100000.0) -> dict:
    return {"ROW_NUM": n, "SALEDATE": day, "SMALLNAME": "양파", "DANQ": "12", "SIZENAME": "대", "LVNAME": "특", "SANNAME": "무안", "TOTQTY": str(kg), "TOTAMT": str(won)}


def test_overlapping_files_count_once_but_equal_trades_in_one_file_stay(tmp_path):
    write(tmp_path / "20240101_20240103.jsonl", [trade("20240101", 1), trade("20240102", 2), trade("20240102", 3)])
    write(tmp_path / "20240102_20240102.jsonl", [trade("20240102", 1), trade("20240102", 2)])  # 같은 날을 다시 받은 파일(줄 번호가 다르다)
    d, quality = Q.read(tmp_path)
    assert quality["rows"] == 5 and quality["overlap_dropped"] == 2 and len(d) == 3
    assert quality["same_values_kept"] == 1  # 금액과 물량이 같은 두 거래는 지우지 않는다
    assert d.groupby("date").kg.sum().to_dict() == {pd.Timestamp("2024-01-01"): 100.0, pd.Timestamp("2024-01-02"): 200.0}


# ------------------------------------------------------------ 판정

def frame(gain: float, n_years: int = 10, per_year: int = 60) -> pd.DataFrame:
    """후보가 기준보다 gain(로그)만큼 정답에 가까운 가짜 예측."""
    rng = np.random.default_rng(0)
    dates = pd.DatetimeIndex([pd.Timestamp(2017 + y, 1, 1) + pd.Timedelta(days=6 * i) for y in range(n_years) for i in range(per_year)])
    noise = rng.normal(0, 0.01, len(dates))
    return pd.DataFrame({"date": dates, "actual": 7.0, "base": 7.10 + noise, "cand": 7.10 - gain + noise, "other": 7.10 - gain + noise,
                         "goal": dates.to_period("M").astype(str)})


def test_only_the_registered_primary_can_pass():
    e = J3.evaluate(frame(0.05), 7, ["cand", "other"], "base", "cand").set_index("method")
    assert e.loc["cand", "decision"] == "BACKTEST_PASSED" and e.loc["other", "decision"] == "EXPERIMENTAL"
    assert e.loc["cand", "ci_high"] < 0 and e.loc["cand", "better_years"] == 5


def test_small_gain_and_no_gain_are_rejected():
    assert J3.evaluate(frame(0.001), 7, ["cand"], "base", "cand").decision.iloc[0] == "REJECTED"  # 0.3%p에 못 미친다
    assert J3.evaluate(frame(-0.02), 7, ["cand"], "base", "cand").decision.iloc[0] == "REJECTED"


def test_too_few_independent_windows_is_inconclusive_not_passed():
    e = J3.evaluate(frame(0.05), 90, ["cand"], "base", "cand")
    assert e.windows.iloc[0] < e.need_windows.iloc[0] or e.decision.iloc[0] == "BACKTEST_PASSED"
    short = frame(0.05, per_year=60)
    short = short[short.date.dt.year.isin([2017, 2018, 2022])]
    assert J3.evaluate(short, 30, ["cand"], "base", "cand").decision.iloc[0] in ("INCONCLUSIVE", "REJECTED")


def test_a_simpler_method_that_is_better_blocks_the_candidate():
    d = frame(0.05).assign(simple=7.0)
    assert J3.evaluate(d, 7, ["cand"], "base", "cand", floor="simple").decision.iloc[0] == "REJECTED"


def test_holm_never_lowers_a_p_value_and_bootstrap_is_reproducible():
    p = J3.holm({"a": 0.01, "b": 0.04, "c": float("nan")})
    assert p["a"] == 0.02 and p["b"] == 0.04 and np.isnan(p["c"])
    block, gain = np.repeat(np.arange(30), 5), np.random.default_rng(1).normal(-0.1, 1, 150)
    assert J3.block_ci(block, gain) == J3.block_ci(block, gain)  # 씨앗 고정


def test_independent_confirmation_needs_three_quarters_of_the_years():
    d = frame(0.05)
    assert J3.confirmed_elsewhere(d, "cand", "base", (2017, 2020))["confirmed"]
    assert not J3.confirmed_elsewhere(d.assign(cand=d.base + 0.01), "cand", "base", (2017, 2020))["confirmed"]


# ------------------------------------------------------------ 실험 기록

def test_registry_keeps_every_field_and_refuses_unknown_stages(tmp_path):
    row = R.row("R3-T-1", decision="REJECTED", commodity="onion", algorithm="x", forecast_horizon="d7")
    assert set(row) == set(R.FIELDS) and len(R.FIELDS) == 27 and row["research_round"] == "R3"
    with pytest.raises(ValueError):
        R.row("R3-T-2", decision="PASS")
    with pytest.raises(ValueError):
        R.row("R3-T-3", decision="REJECTED", made_up_field=1)
    path = tmp_path / "e.jsonl"
    R.record([row], path)
    R.record([R.row("R3-T-1", decision="EXPERIMENTAL")], path)  # 같은 번호는 새 결과로 바뀐다
    assert [r["decision"] for r in R.read(path)] == ["EXPERIMENTAL"]
    with pytest.raises(ValueError):
        R.record([row, row], path)
    assert R.tried("onion", "d7", "x", paths=(path,)) == []


def test_committed_ledger_records_failures_as_well_as_successes():
    rows = R.read()
    if not rows:
        pytest.skip("아직 기록이 없다")
    assert len({r["experiment_id"] for r in rows}) == len(rows)
    assert all(r["decision"] in R.DECISIONS and set(r) == set(R.FIELDS) for r in rows)
    assert sum(r["decision"] == "REJECTED" for r in rows) > 0
    assert not any(r["decision"] in ("PRODUCTION", "PRODUCTION_READY") for r in rows)  # 운영 반영은 사용자 승인 범위다


# ------------------------------------------------------------ 실전 이력

def forecast_row(origin: str, value: float = 1000.0) -> dict:
    row = LV.make_row("mtd", "onion", "current_month", pd.Timestamp(origin), pd.Timestamp(origin), np.log(value), np.log(1000.0), "abc", "2024-01-01T00:00:00+00:00")
    return row


def test_ledger_is_append_only_idempotent_and_detects_edits(tmp_path):
    path = tmp_path / "forecasts.jsonl"
    assert LV.append(path, [forecast_row("2024-05-10"), forecast_row("2024-05-11")]) == 2
    assert LV.append(path, [forecast_row("2024-05-10", 9999.0)]) == 0  # 같은 예측은 다시 쓰지 않는다
    rows = LV.read(path)
    LV.verify(rows)
    assert rows[0]["predicted_price"] == 1000.0 and rows[1]["prev_hash"] == rows[0]["row_hash"]
    rows[0]["predicted_price"] = 1.0
    with pytest.raises(ValueError):
        LV.verify(rows)


def test_ledger_row_has_every_time_field_and_no_actual():
    row = forecast_row("2024-05-10")
    for name in ("forecast_created_at", "prediction_origin", "last_observation_at", "data_cutoff_at", "target_period_start", "target_period_end",
                 "actual_available_at", "model_role", "model_version", "input_hash"):
        assert row[name]
    assert "actual_price" not in row and row["target_period_end"] == "2024-05-31" and row["actual_available_at"] > row["target_period_end"]


def test_scoring_waits_for_the_month_to_end_and_keeps_revisions(tmp_path, monkeypatch):
    monkeypatch.setattr(LV, "LIVE", tmp_path)
    LV.append(tmp_path / "forecasts.jsonl", [forecast_row("2024-05-10", 1100.0)])
    idx = days("2024-01-01", "2024-05-24")
    price = pd.Series(np.log(1000.0), index=idx)
    monkeypatch.setattr(LV.D, "load", lambda data_dir, item: pd.DataFrame({"price": price}))
    monkeypatch.setattr(LV.D, "SERIES", {"onion": ()})
    assert LV.score(Path("."), None, "2024-05-25") == 0  # 5월이 끝나지 않았다
    idx = days("2024-01-01", "2024-06-05")
    price = pd.Series(np.log(1000.0), index=idx)
    assert LV.score(Path("."), None, "2024-06-06") == 1
    assert LV.score(Path("."), None, "2024-06-07") == 0  # 두 번 돌려도 같은 채점을 덧붙이지 않는다
    price = pd.Series(np.log(1050.0), index=idx)  # 통계가 고쳐졌다
    assert LV.score(Path("."), None, "2024-06-20") == 1
    scores = LV.read(tmp_path / "scores.jsonl")
    assert [s["revision"] for s in scores] == [0, 1] and scores[1]["revised_from"] == 1000.0 and scores[0]["ape_pct"] == 10.0
    assert len(LV.read(tmp_path / "forecasts.jsonl")) == 1  # 예측 줄은 건드리지 않는다


def test_status_flags_a_model_that_got_worse(tmp_path, monkeypatch):
    monkeypatch.setattr(LV, "LIVE", tmp_path)
    rows = [forecast_row(f"2024-{m:02d}-10") for m in range(1, 10)]
    LV.append(tmp_path / "forecasts.jsonl", rows)
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps({"forecast_id": r["forecast_id"], "revision": 0, "ape_pct": 9.0, "direction_hit": True}) + "\n"
                                                   for r in rows), encoding="utf-8")
    (tmp_path / "expected.json").write_text(json.dumps({"onion:current_month:mtd": 2.0}), encoding="utf-8")
    assert LV.status().warning.iloc[0] == "DEGRADED"


# ------------------------------------------------------------ 범위

def test_interval_bands_use_only_resolved_errors_and_cover_as_stated():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2017-01-02", "2022-12-30")
    now = np.cumsum(rng.normal(0, 0.01, len(idx))) + 7
    g = pd.DataFrame({"date": idx, "now": now, "last": now, "blend": now, "vol30": 0.01, "vs_normal": rng.normal(0, 0.1, len(idx))})
    g["actual"] = np.append(now[5:], [np.nan] * 5)
    band = PI.bands(g, "d7")
    assert np.isnan(band["resid_all"][:PI.MIN_PAST]).all()  # 정답이 쌓이기 전에는 범위가 없다
    r = PI.score(g, band["conformal"])
    assert 74 <= r.in80.mean() * 100 <= 86
    later = g.copy()
    later.loc[later.index[1000:], "actual"] += 5.0  # 뒤의 정답을 바꿔도 앞의 범위는 그대로다
    assert np.allclose(PI.bands(later, "d7")["resid_all"][:990], band["resid_all"][:990], equal_nan=True)


# ------------------------------------------------------------ 탄력성 나눠 쓰기, 재고 흐름

def test_partial_pooling_lies_between_the_item_and_the_group_and_keeps_the_sign_rule():
    own, other = (-0.2, 0.01), (-0.6, 0.01)
    got = Y.shrink(own, [own, other], "partial")
    assert -0.6 <= got <= -0.2 and Y.shrink(own, [own, other], "pooled") == pytest.approx(-0.4)
    assert Y.shrink((0.3, 0.01), [(0.3, 0.01), (0.5, 0.01)], "pooled") == 0.0  # 생산이 늘면 가격이 오르는 관계는 쓰지 않는다
    assert Y.shrink(own, [own], "partial") == -0.2  # 짝이 없으면 그대로


def test_stock_flow_conserves_mass_and_rejects_impossible_numbers():
    assert ST.closing_stock(100, 50, 10, 80, 5, 3, 2) == 70
    with pytest.raises(ValueError):
        ST.closing_stock(10, 0, 0, 50, 0, 0, 0)
    months = pd.DataFrame({"inflow": [100.0, 0.0], "imports": 0.0, "outflow": [20.0, 30.0], "exports": 0.0, "disposal": 0.0}, index=["m1", "m2"])
    t = ST.roll(50.0, months, 0.1)
    assert t.closing.iloc[-1] == pytest.approx((50 + 100 - 20 - 5) - 30 - 12.5)
    assert (t.opening.iloc[1:].to_numpy() == t.closing.iloc[:-1].to_numpy()).all()


# ------------------------------------------------------------ 거래자료와 구매

def test_transaction_validator_names_each_problem():
    good = pd.DataFrame({"order_date": ["2026-01-05"], "delivery_date": ["2026-01-06"], "commodity": ["onion"], "quantity_kg": [100], "unit_price_won_per_kg": [900]})
    assert B.validate(good) == []
    bad = pd.concat([good, good, good.assign(delivery_date="2026-01-01", quantity_kg=-5, commodity="mango")])
    text = " ".join(B.validate(bad))
    for word in ("입고일이 주문일보다", "입고량", "모르는 품목", "두 번"):
        assert word in text
    assert "필수 칸" in B.validate(good.drop(columns="quantity_kg"))[0]
    assert "개인정보" in " ".join(B.validate(good.assign(business_number="123")))


def test_purchase_simulation_accounts_for_every_kilogram():
    idx = pd.bdate_range("2024-01-01", "2024-12-31")
    price, b = np.full(len(idx), 1000.0), B.BUSINESS[1]
    need = B.demand(idx, b, 0)
    r = B.simulate(idx, price, need, np.zeros(len(idx)), "ss", b)
    assert r["short_kg"] < need.sum() * 0.02 and r["total"] > 0 and r["orders"] > 10
    assert B.simulate(idx, price, need, np.zeros(len(idx)), "ss", b) == r  # 같은 입력이면 같은 결과
    costly = B.simulate(idx, price, need, np.full(len(idx), 0.5), "oper", b)  # 오를 것이라 믿고 가득 채우면 보관비가 더 든다
    assert costly["storage"] > r["storage"]


# ------------------------------------------------------------ 호환성과 보존

def test_no_dataframe_column_named_select_is_read_as_an_attribute():
    """pandas 3.1에는 DataFrame.select가 생겨 d.select가 열이 아니라 메서드를 돌려준다."""
    pattern = re.compile(r"\b(?:j|judged|d|t|s|g|e|df|table)\.select\b(?!\s*=)")
    hits = []
    for path in (*sorted((ROOT / "scripts/research/r2").glob("*.py")), *sorted((ROOT / "scripts/research/r3").glob("*.py"))):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and "itertuples" not in line and "r.select" not in line:
                hits.append(f"{path.name}:{n}")
    assert hits == []


def test_round3_did_not_change_the_production_model():
    """3차의 커밋(기준 커밋 뒤부터 3차 끝까지)만 본다. 그 뒤의 운영 변경과 자동 갱신은 3차가 한 일이 아니다."""
    base, end = "18cd1ffa53aa7a52c9252f044891d77016b94885", "4f6f9674e00eb90858a3bd305a4c7af020df394a"
    try:
        known = all(subprocess.run(["git", "cat-file", "-e", c], cwd=ROOT, capture_output=True).returncode == 0 for c in (base, end))
    except OSError:
        known = False
    if not known:
        pytest.skip("3차의 처음과 끝 커밋이 없는 얕은 복사본")
    diff = subprocess.run(["git", "diff", "--name-only", base, end, "--", "src/farmprice", "web"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert diff == []


def test_round3_outputs_hold_no_keys_and_no_restricted_prices():
    secret = re.compile(r"(serviceKey=|api[_-]?key\s*[=:]\s*\S{8,}|DATA_GO_KR_SERVICE_KEY\s*=\s*\S+|KOSIS_API_KEY\s*=\s*\S+|sk-[A-Za-z0-9]{20,})", re.I)
    for path in (ROOT / "docs/research/round3").rglob("*"):
        if path.is_file() and path.suffix in (".md", ".csv", ".json", ".jsonl", ".yml"):
            assert not secret.search(path.read_text(encoding="utf-8", errors="ignore")), path
    errors = ROOT / "docs/research/round3/data/cuts_r3_errors.csv"
    if errors.exists():  # 다봄 자료는 오차율만 남긴다
        assert not {"price", "won", "원/kg"} & set(pd.read_csv(errors).columns)
