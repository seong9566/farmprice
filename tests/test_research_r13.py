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
