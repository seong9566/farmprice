"""13차 연구 코드의 시험. 원자료 없이 도는 것만 둔다."""

import sys
from pathlib import Path

import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1] / "scripts/research"
for p in ("r13", "r12", "r10", "r8", "r2", "r3"):
    sys.path.insert(0, str(R / p))

from targets13 import UnknownTarget, basis, old12_span, spec  # noqa: E402


@pytest.mark.parametrize("name,kind,start,end", [
    ("next_7day_average", "mean", "2026-12-23", "2026-12-29"),
    ("avg7", "mean", "2026-12-23", "2026-12-29"),
    ("a30", "mean", "2026-12-23", "2027-01-21"),
    ("target_day_7", "point", "2026-12-29", "2026-12-29"),
    ("D7", "point", "2026-12-29", "2026-12-29"),
    ("next_calendar_month", "month", "2027-01-01", "2027-01-31"),
    ("M+3", "month", "2027-03-01", "2027-03-31"),
    ("month:2027-05", "month", "2027-05-01", "2027-05-31"),
    ("shock_up7", "shock", "2026-12-23", "2026-12-29"),
    ("b7", "flow", "2026-12-23", "2026-12-29"),
])
def test_target_names(name, kind, start, end):
    s = spec(name, "2026-12-22")
    assert (s.kind, s.start, s.end) == (kind, pd.Timestamp(start), pd.Timestamp(end))


def test_old_scorer_misread_averages():
    assert not old12_span("next_7day_average") and spec("next_7day_average", "2026-12-22").kind == "mean"
    assert not old12_span("M+1") and spec("M+1", "2026-12-22").kind == "month"


def test_unknown_name_stops():
    with pytest.raises(UnknownTarget):
        spec("next_weekish", "2026-12-22")


def test_r5_rows_without_name():
    assert spec(None, "2026-12-22", "2027-01-01", "2027-01-31").kind == "month"
    s = spec(None, "2026-12-22", "2026-12-23", "2026-12-31")
    assert s.kind == "mean" and s.start == pd.Timestamp("2026-12-23")


def test_definition_by_round():
    assert basis("R2", "point", "apple") == "geo5"
    assert basis("R5", "month", "apple") == "official"
    assert basis("R12", "month", "apple") == "arith5"
    assert basis("R10", "month", "pork_cut:등심") == "parts"


def test_ledger_chain(tmp_path):
    import live13

    p = tmp_path / "s.jsonl"
    live13.append(p, [{"score_id": "a", "ape": 1.0}])
    live13.append(p, [{"score_id": "b", "ape": 2.0}])
    rows = live13.read(p)
    live13.check(rows)
    rows[0]["ape"] = 0.1
    with pytest.raises(SystemExit):
        live13.check(rows)


def test_market_can_resume():
    """나눠 돌린 가상 시장이 한 번에 돌린 것과 같다. 평년 재고(wseas)를 넘겨야 한다."""
    pytest.importorskip("numba")
    import calib12
    import market13 as K
    import numpy as np

    p = K.Par(**{f: getattr(calib12.BASE["pork"], f) for f in calib12.BASE["pork"].__dataclass_fields__})
    s, ws = K.warm(p, 1, 5, 2)
    a = K.run(p, 30, 7, 0, s, ws, lrn=2)["out"]
    b = K.run(p, 13, 7, 0, s, ws, lrn=2)
    c = K.run(p, 17, 7, 13, b["state"], ws, lrn=2)["out"]
    assert np.array_equal(np.concatenate([b["out"], c]), a)


def test_alarm_target_name():
    s = spec("alarm30", "2026-12-29")
    assert (s.kind, s.start, s.end) == ("shock", pd.Timestamp("2026-12-30"), pd.Timestamp("2027-01-28"))


def test_record_rules(tmp_path, monkeypatch):
    import json

    pytest.importorskip("lightgbm")
    import record13 as R

    assert R.final("S", {"R12": 1.0, "S": 2.0}, 12, 26) == (1.0, "R12(전문가 부족)")
    assert R.final("S", {"R12": 1.0, "S": 2.0}, 13, 26) == (2.0, "S")
    row = {"series": "onion", "experts": {"last": 7.0}}
    ex = [row | {"forecast_id": "a", "observed_at": "2027-01-22", "goal": "2027-02"}, row | {"forecast_id": "b", "observed_at": "2027-02-22", "goal": "2027-03"}, row | {"forecast_id": "c", "observed_at": "2026-12-29", "goal": "2027-01"}]
    sc = [{"round": "R13", "target": "m1", "forecast_id": i, "state": s, "actual": 1000.0} for i, s in (("a", "공식"), ("b", "잠정"), ("c", "공식"))]
    (tmp_path / "live").mkdir()
    (tmp_path / "live/experts.jsonl").write_text("\n".join(map(json.dumps, ex)) + "\n")
    (tmp_path / "s.jsonl").write_text("\n".join(map(json.dumps, sc)) + "\n")
    monkeypatch.setattr(R, "OUT", tmp_path)
    monkeypatch.setenv("FARMPRICE_R13_SCORES", str(tmp_path / "s.jsonl"))
    got = R.past("onion", pd.Timestamp("2027-04-22"))
    assert [r["goal"] for r in got] == ["2027-02"] and got[0]["known"] == pd.Timestamp("2027-03-04")
    assert R.past("onion", pd.Timestamp("2027-01-22")) == []


def test_old13_drops_today_and_builds_months(tmp_path):
    import json

    pytest.importorskip("holidays")
    import old13 as O

    for i, amt, tag in (("beef", "CTotAmt", "Cnt"), ("pork", "c_1101eTotAmt", "Cnt")):
        a, m = tmp_path / "ekape_auction_recent" / i, tmp_path / "ekape_auction_month" / i
        a.mkdir(parents=True)
        m.mkdir(parents=True)
        (m / "2026-11_all.jsonl").write_text("{}\n")
        rows = [{"gradeNm": "등외제외", "auctYmd": d, amt: p, amt.replace("Amt", "Cnt"): n} for d, p, n in (("20261201", "100", "1"), ("20261202", "200", "3"), ("20270104", "999", "5"))]
        (a / "x.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    got = O.livestock(tmp_path)
    assert got["beef"]["만든 달"] == ["202612"]                       # 끝나지 않은 1월은 만들지 않는다
    r = json.loads((tmp_path / "ekape_auction_month/pork/zz_live.jsonl").read_text())
    assert r["c_1101eTotAmt"] == "175" and r["reqStartYmd"] == "20261201"
