"""6차 연구 코드: 실전 기록 규칙, 충격 분해·구매·범위의 시점, 적응형의 누수."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

R6 = Path(__file__).parents[1] / "scripts/research/r6"
sys.path[:0] = [str(R6)]
import live6

pytest.importorskip("scipy")
KST = live6.KST


def frame(date="2026-12-23", goal="2027-01", **kw):
    return pd.DataFrame([{"item": "pork", "goal": goal, "k": 1, "date": pd.Timestamp(date), "last": np.log(5600), "oper": np.log(5500), "adapt_smooth": np.log(5550), "ma7": np.nan, **kw}])


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=KST)


def test_live_refuses_before_data_is_available_and_started_periods():
    rows, refused = live6.build(frame(), at("2026-12-23T23:59"), "v" * 12, [])
    assert not rows and "공개" in refused[0]
    rows, refused = live6.build(frame(), at("2026-12-24T00:00"), "v" * 12, [])
    assert {r["model_name"] for r in rows} == {"oper", "adapt_smooth", "last"}  # 결측 모델은 적지 않는다
    assert rows[0]["issued_at"].endswith("+09:00") and rows[0]["actual_available_at"] == "2027-02-03"
    rows, refused = live6.build(frame(goal="2026-12"), at("2026-12-24T09:00"), "v" * 12, [])
    assert not rows and "PURE_FUTURE" in refused[0]


def test_live_uses_korean_date_across_utc_midnight():
    # UTC로는 아직 12/31이지만 한국은 1/1이라 1월 예측은 이미 시작한 기간이다
    now = datetime.fromisoformat("2026-12-31T15:30:00+00:00").astimezone(KST)
    rows, refused = live6.build(frame(date="2026-12-30"), now, "v" * 12, [])
    assert not rows and "이미 시작" in refused[0]


def test_live_skips_stale_input_and_marks_model_change():
    first, _ = live6.build(frame(), at("2026-12-24T09:00"), "a" * 12, [])
    again, refused = live6.build(frame(), at("2026-12-25T09:00"), "a" * 12, first)
    assert not again and all("묵은 입력" in r for r in refused)
    changed, _ = live6.build(frame(), at("2026-12-25T09:00"), "b" * 12, first)
    assert all(r["model_changed"] for r in changed) and not {r["forecast_id"] for r in changed} & {r["forecast_id"] for r in first}
    assert live6.build(frame(date="2026-12-10"), at("2026-12-25T09:00"), "a" * 12, [])[0][0]["stale_input"]


def test_live_score_waits_ignores_nan_and_versions_revisions():
    rows, _ = live6.build(frame(), at("2026-12-24T09:00"), "a" * 12, [])
    goal = pd.Period("2027-01", freq="M")
    true = lambda v: {"pork": pd.Series({goal: v})}
    assert live6.evaluate(rows, true(np.log(5000)), at("2027-02-02T23:59"), [])[0] == []
    assert live6.evaluate(rows, true(np.nan), at("2027-02-03T00:00"), [])[1]["정답 없음"] == len(rows)
    one, _ = live6.evaluate(rows, true(np.log(5000)), at("2027-02-03T00:00"), [])
    assert one[0]["revision"] == 0 and {r["ape"] for r in one} == {10.0, 11.0, 12.0}
    assert live6.evaluate(rows, true(np.log(5000)), at("2027-02-04T00:00"), one)[0] == []
    two, _ = live6.evaluate(rows, true(np.log(5050)), at("2027-03-04T00:00"), one)
    assert two[0]["revision"] == 1 and two[0]["previous_actual"] == 5000.0


def test_live_chain_detects_edit_delete_and_tail_cut(tmp_path):
    rows, _ = live6.build(frame(), at("2026-12-24T09:00"), "a" * 12, [])
    with pytest.raises(ValueError, match="두 번"):
        live6.append(tmp_path, "forecasts.jsonl", [rows[0], dict(rows[0])], ("forecast_id",))
    assert live6.append(tmp_path, "forecasts.jsonl", rows, ("forecast_id",)) == 3
    assert live6.append(tmp_path, "forecasts.jsonl", rows, ("forecast_id",)) == 0
    path = tmp_path / "forecasts.jsonl"
    good = path.read_text().splitlines()
    edited = json.dumps({**json.loads(good[0]), "predicted_price": 1.0}, ensure_ascii=False)
    for bad in ([edited, *good[1:]], [good[0], good[2]], good[:2], []):
        path.write_text("".join(x + "\n" for x in bad))
        with pytest.raises(ValueError):
            live6.verify(tmp_path)
    path.write_text("".join(x + "\n" for x in good))
    live6.verify(tmp_path)


def test_purchase_error_uses_only_published_goals():
    buy6 = pytest.importorskip("buy6")
    goals = pd.period_range("2015-01", periods=30, freq="M")
    g = pd.DataFrame({"goal": goals.astype(str), "actual": 0.0, "f": np.arange(30.0), "known_at": (goals + 1).to_timestamp() + pd.Timedelta(days=2), "origin": (goals - 1).to_timestamp() + pd.Timedelta(days=21)})
    out = buy6.published_mae(g, "f")
    # 마지막 결정일은 목표 달 29의 앞달 22일이라, 목표 달 27까지만 공개되어 있다
    assert out[-1] == pytest.approx(np.arange(28).mean())
    assert np.isinf(out[5])


def test_purchase_pays_next_trading_day_price():
    buy6 = pytest.importorskip("buy6")
    a = {"cap": 10, "hold": 0, "waste": -buy6.INTEREST, "shrink": 0, "quality": 0, "delivery": 0, "short": 0, "unit": 1, "fresh": 10}
    days, price = pd.date_range("2026-01-01", periods=4), np.array([100.0, 200.0, 300.0, 400.0])
    cost, orders, _ = buy6.simulate(days, price, np.ones(4, bool), np.array([3.0, -1, -1, -1]), a)
    assert orders == 1 and cost.tolist() == pytest.approx([100, 200, 200, 200])


def noise(n=900, seed=0):
    rng = np.random.default_rng(seed)
    slow = fast = 0.0
    y = np.empty(n)
    for i in range(n):
        slow, fast = 0.99 * slow + rng.normal(0, 0.02), 0.6 * fast + rng.normal(0, 0.03)
        y[i] = slow + fast + rng.normal(0, 0.005)
    return y


def test_shock_filter_never_looks_ahead_and_orders_half_lives():
    pytest.importorskip("numba")
    shock6 = pytest.importorskip("shock6")
    y, one = noise(), np.ones(900)
    gap = one.astype(np.int64)
    phi1, phi2, *_ = v = shock6.fit(y, gap, one, "shock2")
    assert phi1 > phi2
    changed = y.copy()
    changed[600:] += 5
    a, b = (shock6.kalman(s, gap, one, *v, False, False)[1] for s in (y, changed))
    assert np.array_equal(a[:600], b[:600]) and not np.allclose(a[600:], b[600:])


def table(change_after=None):
    """작은 돼지 표. change_after 뒤에 알려진 정답과 신호를 바꾼다."""
    rng, rows = np.random.default_rng(1), []
    for m in pd.period_range("2015-01", "2019-12", freq="M"):
        goal, level, actual = m + 1, rng.normal(0, 0.05), rng.normal(0, 0.08)
        for on in (5, 15, 25):
            origin = m.to_timestamp() + pd.Timedelta(days=on - 1)
            sig = level + rng.normal(0, 0.02, 8)
            late = change_after is not None and origin > change_after
            known = (goal + 1).to_timestamp() + pd.Timedelta(days=2)
            y = level * 0.5 + actual + (3.0 if change_after is not None and known > change_after else 0)
            sig = sig + (3.0 if late else 0)
            rows.append({"item": "pork", "month": str(m), "on": on, "k": 1, "goal": str(goal), "oper": 0.0, "oper_now": 0.0, "season": 0.01, "normal": 0.0, "actual": y, "seen": on * 0.7, "s": on / 30, "vol": 0.02,
                         **dict(zip(("last", "ma3", "ma7", "ma14", "ma30", "mtd", "mtd_w", "whole"), sig, strict=True)), "reanchor": sig[0], "stack": np.nan, "known_at": known, "origin": origin})
    return pd.DataFrame(rows)


def test_adaptive_weights_ignore_everything_unpublished():
    adapt6 = pytest.importorskip("adapt6")
    cut = pd.Timestamp("2018-06-15")
    a, b = adapt6.run(table())[0], adapt6.run(table(cut))[0]
    names = ["adapt_smooth", "fixed_share", "hedge", "bma", "stacking", "dynamic_pick", "gated_mix"]
    old = a.origin <= cut
    assert np.allclose(a.loc[old, names], b.loc[old, names]) and not np.allclose(a.loc[~old, "adapt_smooth"], b.loc[~old, "adapt_smooth"])


def test_interval_width_ignores_unpublished_answers():
    unc6 = pytest.importorskip("unc6")
    cut = pd.Timestamp("2018-06-15")
    out = []
    for t in (table(), table(cut)):
        t["sigma"] = 0.05
        q = unc6.intervals(t, "oper")
        q["origin"] = pd.to_datetime(q.month + "-01") + pd.to_timedelta(q.on - 1, unit="D")
        out.append(q[(q.origin <= cut) & (q.method != "cqr")])
    assert len(out[0]) > 50 and np.allclose(out[0].high, out[1].high) and np.allclose(out[0].low, out[1].low)


def test_revision_features_and_learning_use_published_goals_only():
    rev6 = pytest.importorskip("rev6")
    cuts = pd.period_range("2012-01", "2018-12", freq="M")
    rng = np.random.default_rng(0)
    base = pd.DataFrame([{"cut": str(c), "month": str(c + h), "h": h, "oper": rng.normal(), "actual": np.sin((c + h).ordinal)} for c in cuts for h in range(1, 10)])
    other = base.copy()
    other.loc[other.month > "2017-06", "actual"] += 9
    x, y = (rev6.features(d) for d in (base, other))
    same = x.cut.astype(str) <= "2017-06"
    assert np.allclose(x.loc[same, ["rev", "bias"]], y.loc[same, ["rev", "bias"]], equal_nan=True)
    p, q = (rev6.learn(d[d.h == 2], ["rev", "bias"])[0] for d in (x, y))
    use = same[x.h == 2].to_numpy()
    assert np.allclose(p[use], q[use]) and np.abs(p[use]).sum() > 0


def test_earlier_live_records_are_untouched():
    """5차까지의 실전 기록은 6차를 시작한 커밋과 같아야 한다."""
    import subprocess

    root = R6.parents[2]
    for r in (3, 4, 5):
        path = f"docs/research/round{r}/live/forecasts.jsonl"
        old = subprocess.run(["git", "show", f"33bb423:{path}"], cwd=root, capture_output=True, text=True, check=False)
        if old.returncode:
            pytest.skip("얕은 복제라 옛 커밋이 없음")
        assert (root / path).read_text(encoding="utf-8").startswith(old.stdout)


def assume(**kw):
    return {"cap": 10, "hold": 0, "waste": 0, "shrink": 0, "quality": 0, "delivery": 0, "short": 0.2, "unit": 1, "fresh": 10, **kw}


def test_purchase_daily_target_survives_weekends_and_unit_rounds_up():
    """감사에서 찾은 결함: 주말마다 품절, 5일 단위 내림으로 주문이 늘 0."""
    buy6 = pytest.importorskip("buy6")
    days = pd.date_range("2026-01-05", periods=40)  # 월요일부터 금요일까지
    trade = days.dayofweek.to_numpy() < 5
    on = np.flatnonzero(trade)
    arrive = lambda t: on[min(np.searchsorted(on, t, side="right"), len(on) - 1)]
    cover = np.array([max(1, arrive(t + 1) - t - 1) for t in range(len(days))], float)
    assert cover[3] == 3 and cover[4] == 2 and cover[0] == 1  # 목요일 저녁에는 금·토·일 몫이 있어야 한다
    _, _, short = buy6.simulate(days, np.full(40, 100.0), trade, cover, assume())
    assert short == 1  # 처음 하루만
    _, orders, short = buy6.simulate(days, np.full(40, 100.0), trade, cover, assume(unit=5, cap=45))
    assert orders > 0 and short <= 1


def test_purchase_delivery_quality_and_shortage_by_hand():
    buy6 = pytest.importorskip("buy6")
    a = assume(waste=-buy6.INTEREST, delivery=0.05, quality=0.03, fresh=2, cap=4)
    cost, orders, short = buy6.simulate(pd.date_range("2026-01-01", periods=5), np.full(5, 100.0), np.ones(5, bool), np.array([4.0, -1, -1, -1, -1]), a)
    assert (orders, short) == (1, 1) and cost.tolist() == pytest.approx([120] + [(4 * 101.5 + 5) / 4] * 4)


def test_interval_score_coverage_and_wis_by_hand():
    unc6 = pytest.importorskip("unc6")
    t = pd.DataFrame({"item": "beef", "center": "oper", "method": "fixed", "goal": ["2023-01", "2023-02"], "actual": [0.0, 0.3], "forecast": 0.0, "level": 0.8, "low": -0.1, "high": 0.1})
    r = unc6.calibration(t).iloc[0]
    assert r.coverage == 50 and r.interval_score == pytest.approx((20 + 20 + 10 * 20) / 2)
    assert r.wis == pytest.approx((0.5 * 15 + 0.1 * 120) / 1.5)


def test_fixed_corrections_are_measured_from_operating_current_month():
    """채점 전에 고친 결함: 0.5 보정의 기준점은 당월 어림이 아니라 운영이 본 이번 달이다."""
    score6 = pytest.importorskip("score6")
    d = pd.DataFrame([{"item": "pork", "seen": 5.0, "oper": 1.0, "oper_now": 0.8, "whole": 9.0, "mtd": 1.0, "mtd_w": 1.2, "last": 0.6, "ma3": 0.8, "ma7": 1.4}, {"item": "pork", "seen": np.nan, "oper": 2.0}])
    out = score6.corrections(d)
    assert out.loc[0, ["mtd_05", "S_mtd", "S_last", "S_ma3", "S_ma7"]].tolist() == pytest.approx([1.2, 1.1, 0.9, 1.0, 1.3])
    assert (out.loc[1, ["mtd_05", "S_last"]] == 2.0).all()


def test_kalman_first_step_and_gap_by_hand():
    pytest.importorskip("numba")
    shock6 = pytest.importorskip("shock6")
    _, st = shock6.kalman(np.array([1.0]), np.array([2], np.int64), np.ones(1), 0.9, 0.5, 0.01, 0.02, 0.1, False, False)
    p0 = 0.81 * (0.81 * 0.05 + 0.01) + 0.01
    p1 = 0.25 * (0.25 * 0.002 + 0.02) + 0.02
    assert st[0].tolist() == pytest.approx([p0 / (p0 + p1 + 0.1), p1 / (p0 + p1 + 0.1)])
