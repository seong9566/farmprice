"""8차 연구 코드: 미래 값이 특징에 들어가지 않는지, 구매 모의의 재고, 실전 기록, 판정 표기."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "scripts/research/r8"), str(ROOT / "scripts/research/r7")]
pytest.importorskip("lightgbm")
pytest.importorskip("holidays")
pytest.importorskip("scipy")
import econ8
import frame8


def test_before_never_looks_ahead_and_drops_stale():
    s = pd.Series([1.0, 2.0, 3.0], pd.to_datetime(["2024-01-01", "2024-01-10", "2024-01-20"]))
    got = frame8.before(s, pd.to_datetime(["2023-12-31", "2024-01-09", "2024-01-10", "2024-01-30"]), 9)
    assert np.isnan(got[0]) and got[1] == 1.0 and got[2] == 2.0 and np.isnan(got[3])


def weeks(now, g8, gap=0):
    date = pd.date_range("2024-01-01", periods=len(now), freq="7D")
    now = np.log(np.asarray(now, float))
    y = np.append(now[1:], now[-1]) - now
    return pd.DataFrame({"date": date, "now_abs": now, "y": y, "g8": g8, "season_full": 0.0, "ma30": 0.0})


def test_buyer_skips_the_week_it_already_stocked():
    r = econ8.buyer(weeks([100, 110, 120, 130] * 10, 1.0), 0.0)  # 언제나 오른다고 예측
    assert r["use_forecast_pct"] <= 50.0  # 산 다음 주에는 사지 않으므로 절반을 넘을 수 없다


def test_buyer_is_compared_with_plain_weekly_buying():
    r = econ8.buyer(weeks([100.0] * 30, -1.0), 0.05)
    assert r["save_weekly_pct"] == 0 and r["best_no_forecast"] == "weekly" and r["extra_vs_best_pp"] == 0


def test_live_records_flag_targets_that_already_passed():
    rows = [json.loads(x) for x in (ROOT / "docs/research/round8/live/forecasts.jsonl").open(encoding="utf-8")]
    assert len({r["forecast_id"] for r in rows}) == len(rows)
    for r in rows:
        pure = r["target_period_start"] > r["issued_at"][:10]
        assert (r["future_status"] == "순수 미래") == pure
        assert r["actual_price"] is None


def test_report_has_no_unfilled_table():
    for name in ("FARMPRICE_R8_COMPREHENSIVE_REPORT.md", "FARMPRICE_R8_SUPPORT_DOCS.md"):
        assert "{{" not in (ROOT / "docs/research/round8" / name).read_text(encoding="utf-8")
