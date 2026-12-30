"""13차 공통: 경로, 기간, 판정 함수(12차 것을 그대로 씀), 실험 기록."""

from __future__ import annotations

import csv
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).parent
R = HERE.parent
sys.path[:0] = [str(HERE), str(R / "r12"), str(R / "r10"), str(R / "r8"), str(R / "r2")]
from common12 import KO, RAW, SIX, W, ape, boot, full, holm, judge, view22, view_end  # noqa: E402, F401

OUT = W / "r13"
A, B = ("2016-01", "2021-12"), ("2022-01", "2026-11")


def log(part: str, name: str, period: str, metric: str, value: float, note: str = "") -> None:
    """실험 기록. 떨어진 것까지 모두 남긴다."""
    p = OUT / "experiments13.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["at", "part", "name", "period", "metric", "value", "note"])
        w.writerow([dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), part, name, period, metric, round(float(value), 5), note])
