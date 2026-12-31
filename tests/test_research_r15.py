"""15차 실전 원장의 약속: 기준일과 해 바뀜, 때 이른 채점 막기, 자료 지연과 정정, 원장 변경 찾기. 연구 자료 없이 돈다."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

R15 = Path(__file__).resolve().parents[1] / "scripts/research/r15"
pytest.importorskip("lightgbm")
pytest.importorskip("numba")


@pytest.fixture()
def live(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", [str(R15), *sys.path])
    monkeypatch.setenv("FARMPRICE_R15_LIVE", str(tmp_path / "live"))
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location("live15_t", R15 / "live15.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    except (OSError, ModuleNotFoundError) as e:
        pytest.skip(f"연구 자료 없음: {e}")
    m.LIVE = tmp_path / "live"
    m.supply_truth = lambda: {"pork_slaughter": pd.Series([np.log(1.5e6)], pd.PeriodIndex(["2027-01"], freq="M"))}
    yield m
    for k in set(sys.modules) - before:
        if k in ("common15", "live15_t"):
            sys.modules.pop(k, None)


def daily(a, b, price=5000.0, jump=None):
    d = pd.bdate_range(a, b)
    x = pd.Series(np.log(price), d)
    if jump:
        x[jump[0]:] += np.log(jump[1])
    return x


def row(series="pork", target="m1", start="2027-01-01", end="2027-01-31", ready="2027-02-04", **k):
    return {"kind": "price", "series": series, "target_name": target, "target_start": start, "target_end": end, "observed_at": "2026-12-22", "scoreable_from": ready, "future_status": "순수 미래", "prediction": 5250.0, "interval80": [4900, 5600], "compare": {"12차": 4750.0}, "forecast_id": f"{series}:{target}", **k}


def put(m, rows, name="L.jsonl"):
    p = m.LIVE / name
    m.append(p, rows, "forecast_id")
    return {"R15": p}


def test_waits_until_period_ends_then_scores_mean(live):
    led = put(live, [row()])
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-02-03")}
    assert set(live.score("2027-02-03", ledgers=led).state) == {"대기"}
    d = live.score("2027-02-04", ledgers=led)
    assert set(d.state) == {"공식"} and np.allclose(sorted(d.error), [5, 5]) and d[d.model == "최종"].in80.all()


def test_late_data_is_reported_not_scored(live):
    led = put(live, [row()])
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-01-20")}
    d = live.score("2027-02-20", ledgers=led)
    assert d.state.eq("대기").all() and "2027-01-20" in d.why.iloc[0]
    assert live.read(live.LIVE / "scores15.jsonl") == []


def test_correction_keeps_old_line(live):
    led = put(live, [row()])
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-02-10")}
    live.score("2027-02-10", ledgers=led)
    live.score("2027-02-11", ledgers=led)
    assert len(live.read(live.LIVE / "scores15.jsonl")) == 2                     # 같은 정답은 다시 적지 않는다
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-02-10", 5100)}
    live.score("2027-02-12", ledgers=led)
    z = live.read(live.LIVE / "scores15.jsonl")
    live.check(z)
    assert [r["revision"] for r in z] == [0, 0, 1, 1] and z[0]["actual"] == pytest.approx(5000)


def test_tamper_is_caught(live):
    led = put(live, [row(), row(target="m2", forecast_id="b")])
    s = led["R15"].read_text(encoding="utf8").replace("5250.0", "5000.0", 1)
    led["R15"].write_text(s, encoding="utf8")
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-02-10")}
    with pytest.raises(SystemExit):
        live.score("2027-02-10", ledgers=led)
    with pytest.raises(SystemExit):
        live.append(led["R15"], [row(forecast_id="c")], "forecast_id")


@pytest.mark.parametrize("h,start,ready", [(1, "2027-01-01", "2027-02-04"), (12, "2027-12-01", "2028-01-04"), (14, "2028-02-01", "2028-03-04")])
def test_year_rollover(live, h, start, ready):
    end = str(pd.Period(start[:7], "M").end_time.date())
    led = put(live, [row(target=f"m{h}", start=start, end=end, ready=ready)])
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2028-06-30")}
    assert set(live.score(ready, ledgers=led).state) == {"공식"}


def test_event_counts_only_new_ones(live):
    a = {"kind": "alarm", "series": "pork", "cut": 0.1, "final": "zz", "prices": {"새 급등 확률": 0.7, "새 급락 확률": 0.2}, "future_status": "일부 관측", "scoreable_from": "2027-01-09"}
    led = put(live, [{**row(), **a, "target_name": "event7", "target_end": "2027-01-05", "observed_at": "2026-12-29"}])
    live.load_series = lambda p=None: {"pork": daily("2025-06-01", "2027-01-08", jump=("2027-01-04", 1.2))}
    d = live.score("2027-01-09", ledgers=led).set_index("measure")
    assert d.actual["새 급등 확률"] == 1 and d.actual["새 급락 확률"] == 0
    live.LIVE = live.LIVE / "b"
    live.load_series = lambda p=None: {"pork": daily("2025-06-01", "2027-01-08", jump=("2026-12-20", 1.2))}
    assert live.score("2027-01-09", ledgers=led).set_index("measure").actual["새 급등 확률"] == 0


def test_supply_row(live):
    r = {**row(series="pork_slaughter", target="s1"), "kind": "supply", "prediction": 1.53e6, "compare": {}}
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-02-10")}
    d = live.score("2027-02-10", ledgers=put(live, [r]))
    assert d.error.iloc[0] == pytest.approx(2, abs=0.01)


def test_missing_slots_stop_recording(live, monkeypatch):
    monkeypatch.setattr(live, "rows_now", lambda issued: ([{"slot": "pork:m1", "kind": "price", "forecast_id": "x"}], {"onion:m1": "모델 값 없음"}))
    with pytest.raises(SystemExit, match="비어"):
        live.record("2027-01-23T10:00:00+09:00")
    assert not (live.LIVE / "forecasts.jsonl").exists()


def test_no_hard_coded_dates_in_recorder():
    s = (R15 / "live15.py").read_text(encoding="utf8").split("def expect()")[1].split("def judge_row")[0]
    assert "2026-" not in s and "2027)" not in s


def test_frozen_rules_exist():
    z = json.loads((R15 / "frozen15.json").read_text(encoding="utf8"))
    assert {"crop", "herd", "price", "twin"} <= set(z)


def test_partial_month_is_not_official(live):
    led = put(live, [row()])
    x = daily("2026-01-01", "2027-02-10")
    live.load_series = lambda p=None: {"pork": x[(x.index < "2027-01-05") | (x.index > "2027-01-25")]}
    assert live.score("2027-02-10", ledgers=led).state.eq("대기").all()
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-01-26")}
    assert live.score("2027-02-10", ledgers=led).state.eq("대기").all()


def test_deleted_tail_is_caught(live):
    p = put(live, [row(), row(forecast_id="b")])["R15"]
    p.write_text(p.read_text(encoding="utf8").splitlines()[0] + "\n", encoding="utf8")
    with pytest.raises(SystemExit, match="줄 수"):
        live.append(p, [row(forecast_id="c")], "forecast_id")


def test_one_row_per_slot_and_no_backdating(live, monkeypatch):
    assert "model_version']}\"" not in (R15 / "live15.py").read_text(encoding="utf8").split("def rows_now")[1].split("def record")[0]
    monkeypatch.setattr(live, "rows_now", lambda issued: ([{"slot": s, "kind": "supply", "forecast_id": s} for s in live.expect()], {}))
    with pytest.raises(SystemExit, match="발행 시각"):
        live.record("2020-01-01T10:00:00+09:00")


def test_corrected_line_is_scored_but_marked(live):
    a = row(forecast_id="r15:x")
    led = put(live, [a, row(forecast_id="r15:x:정정1", prediction=5000.0, corrects="r15:x")])
    live.load_series = lambda p=None: {"pork": daily("2026-01-01", "2027-02-10")}
    d = live.score("2027-02-10", ledgers=led)
    d = d[d.model == "최종"]
    assert list(d.status) == ["정정됨", "순수 미래"] and d.error.iloc[0] > d.error.iloc[1]
