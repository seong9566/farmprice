"""5차 연구 코드의 시험: 당월 보정의 미래 값 유출, 앞으로만 거르기, 판정, 범위, 실전 기록."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("holidays")
ROOT = Path(__file__).parents[1]
for folder in ("scripts/research/r3", "scripts/research/r2", "scripts/research", "scripts/research/r4", "scripts/research/r5"):
    sys.path.insert(0, str(ROOT / folder))
import dyn_ls as L  # noqa: E402
import fetch_kmta_daily as K  # noqa: E402
import fix4 as F  # noqa: E402
import judge5 as J  # noqa: E402
import live5  # noqa: E402
import regime5 as G  # noqa: E402
import supply5 as S  # noqa: E402
import unc5 as U  # noqa: E402

CUT = pd.Period("2018-06", freq="M")


def days(seed=0, start="2012-01-01", end="2020-12-31"):
    day, rng = pd.bdate_range(start, end), np.random.default_rng(seed)
    return pd.DataFrame({"price": 4000 * np.exp(rng.normal(0, 0.02, len(day)).cumsum()), "heads": rng.integers(800, 2000, len(day)).astype(float), "era": "old"}, day)


def panel(d):
    """운영 예측 대신 지난달 값을 그대로 쓰는 표."""
    month = np.log((d.price * d.heads).groupby(d.index.to_period("M")).sum() / d.heads.groupby(d.index.to_period("M")).sum())
    o = L.origins(d)
    o[list(L.SIGNALS)] = np.log(o[list(L.SIGNALS)])
    o["rest"] = np.log(o.rest)
    o = L.pace(o, o.month.map(month))
    before = o.month.map(lambda m: month.get(m - 1, np.nan))
    goal = o.month + 1
    t = o.assign(k=1, goal=goal, oper=before, oper_now=before, actual=goal.map(month), month_actual=o.month.map(month)).dropna(subset=["oper"])
    return L.correct(t)


def test_corrections_do_not_move_when_later_prices_change():
    d = days()
    later = d.copy()
    later.loc[later.index >= CUT.to_timestamp() + pd.Timedelta(days=15), "price"] *= 3  # 6월 16일부터 바꾼다
    a, b = panel(d), panel(later)
    skip = ["actual", "month_actual", "rest", "pace"]  # 정답
    keep = lambda t: t[(t.month < CUT) | ((t.month == CUT) & (t.on <= 15))].drop(columns=skip).reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(keep(a), keep(b))
    assert keep(a).I_item.notna().sum() > 250
    assert not np.allclose(a[a.month > CUT].H_0_5 if "H_0_5" in a else a[a.month > CUT]["H_0.5"], b[b.month > CUT]["H_0.5"])


def test_fixed_correction_is_the_given_formula():
    t = panel(days(1))
    want = np.exp(t.oper) * (np.exp(t.mtd_w) / np.exp(t.oper_now)) ** 0.5
    np.testing.assert_allclose(np.exp(t["H_0.5"]), want)
    np.testing.assert_allclose(t["H_0.0"], t.oper)


def test_month_to_date_uses_heads_and_only_days_up_to_the_origin():
    d = days(2)
    r = L.origins(d).query("month == @CUT and on == 15").iloc[0]
    g = d["2018-06-01":"2018-06-15"]
    assert r.seen == len(g) and r["last"] == g.price.iloc[-1]
    assert r.mtd_w == pytest.approx((g.price * g.heads).sum() / g.heads.sum())


def test_hmm_filter_does_not_look_ahead():
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.normal(0, 0.01, 150), rng.normal(0, 0.08, 60), rng.normal(0, 0.01, 90)])
    model = G.learn(y[:200])
    whole, _ = G.filtered(y, *model)
    part, _ = G.filtered(y[:230], *model)
    np.testing.assert_allclose(whole[:230], part)
    assert whole[160:200, 1].mean() > 0.8 > 0.3 > whole[100:140, 1].mean()


def test_dynamic_weights_use_only_finished_targets():
    month = pd.period_range("2015-01", "2019-12", freq="M")
    rng = np.random.default_rng(3)
    y = rng.normal(7, 0.2, len(month))
    g = pd.DataFrame({"month": month.astype(str), "goal": (month + 1).astype(str), "on": 8, "actual": y, "oper_live": y + rng.normal(0, 0.1, len(y)), "stack": y + rng.normal(0, 0.05, len(y)), "risky": 0.3})
    changed = g.copy()
    changed.loc[changed.goal >= "2018-01", "actual"] += 1
    a, b = G.combine(g), G.combine(changed)
    use = a.month <= "2018-01"  # 2018-01에 만든 예측은 2018-01이 목표인 정답을 아직 모른다
    np.testing.assert_allclose(a.dma[use], b.dma[use])


def frame(gain, start="2010-01", end="2024-12"):
    month = pd.period_range(start, end, freq="M")
    rng = np.random.default_rng(0)
    y, e = rng.normal(8, 0.1, len(month)), rng.normal(0, 0.1, len(month))
    return pd.DataFrame({"month": (month - 1).astype(str), "goal": month.astype(str), "actual": y, "oper": y + e, "last": y + 1.5 * e, "new": y + e * gain})


def test_judge_needs_both_bases_and_both_periods():
    period = {"main": ("2010-01", "2019-12"), "other": ("2020-01", "2024-12")}
    assert set(J.judge(frame(0.7), ["new"], ["oper", "last"], "new", period).decision) == {"BACKTEST_PASSED"}
    assert set(J.judge(frame(0.98), ["new"], ["oper", "last"], "new", period).decision) == {"REJECTED"}
    bad = frame(0.7)
    late = bad.goal >= "2020"
    bad.loc[late, "new"] = bad.actual[late] + 0.4
    assert set(J.judge(bad, ["new"], ["oper", "last"], "new", period).decision) == {"REJECTED"}
    assert set(J.judge(frame(0.7), ["new"], ["oper"], "", period).decision) == {"EXPERIMENTAL"}


def test_intervals_do_not_use_unfinished_errors():
    g = frame(1.0).assign(on=8)
    changed = g.copy()
    changed.loc[changed.goal >= "2018-01", "actual"] += 2
    a, b = U.intervals(g, "oper"), U.intervals(changed, "oper")
    use = a.month <= "2018-01"
    np.testing.assert_allclose(a.width_adaptive[use], b.width_adaptive[use])
    c = U.coverage(a, "2015-01", "2024-12")
    assert 70 < c["coverage_adaptive"] < 90


def test_structural_model_learns_only_from_finished_months():
    rng, rows = np.random.default_rng(0), []
    for s in S.CROPS:
        for year in range(2012, 2024):
            gap, now, stock = rng.normal(0, 0.1, 3)
            for m in range(1, 13):
                phase = "old" if m <= 3 else "main"
                rows.append({"series": s, "year": year, "month": pd.Period(year=year, month=m, freq="M"), "phase": phase, "normal": 7.0, "now": now, "stock": stock, "gap_expected": gap, "gap_actual": gap,
                             "actual": 7 + 0.8 * now * (phase == "old") - 2 * gap * (phase == "main") + rng.normal(0, 0.02)})
    d = pd.DataFrame(rows)
    changed = d.copy()
    changed.loc[changed.month >= "2019-12", "actual"] += 1
    a, b = (S.walk(x, "gap_actual", "gap_expected", True) for x in (d, changed))
    use = (d.year <= 2020).to_numpy() & np.isfinite(a)
    np.testing.assert_allclose(a[use], b[use])
    late = (d.year == 2023).to_numpy()
    assert np.abs(a[late] - d.actual[late]).mean() < np.abs(d.normal[late] - d.actual[late]).mean() / 2


def test_kmta_table_is_read_and_blank_days_are_dropped(tmp_path):
    head = [["구분", "탕박"], ["가격", "전일대비", "낙찰두수"]]
    full = {"date": "2020-06-15", "rows": [*head, ["전국", "5,000", "10", "1,000"], ["전국(제주제외)", "4,900", "10", "900"]]}
    blank = {"date": "2020-06-16", "rows": [*head, ["전국", "", "", ""], ["전국(제주제외)", "", "", ""]]}
    (tmp_path / "pork_daily.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (full, blank)), encoding="utf-8")
    d = K.load(tmp_path, "pork")
    assert d.index.tolist() == [pd.Timestamp("2020-06-15")] and d.price.iloc[0] == 4900 and d.heads.iloc[0] == 900


def test_eligibility_separates_started_targets_and_keeps_old_records():
    t = F.eligibility(ROOT)
    assert (t["round"] == "r4").sum() == 265
    r4 = t[t["round"] == "r4"]
    assert r4.forecast_origin.value_counts().to_dict() == {"2026-11-30": 185, "2026-12-22": 80}
    started = pd.to_datetime(r4.target_period_start) <= pd.to_datetime(r4.forecast_created_at, utc=True).dt.tz_convert("Asia/Seoul").dt.tz_localize(None).dt.normalize()
    assert (started == (r4.eligibility != "pure_future")).all()


def test_live_log_is_chained(tmp_path, monkeypatch):
    monkeypatch.setattr(live5, "LIVE", tmp_path)
    assert live5.append("forecasts.jsonl", [{"forecast_id": "a", "v": 1}, {"forecast_id": "b", "v": 2}], "forecast_id") == 2
    assert live5.append("forecasts.jsonl", [{"forecast_id": "a", "v": 9}], "forecast_id") == 0
    live5.verify()
    path = tmp_path / "forecasts.jsonl"
    path.write_text(path.read_text().replace('"v": 1', '"v": 5'))
    with pytest.raises(SystemExit):
        live5.verify()
