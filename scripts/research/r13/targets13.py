"""1~12차 실전 기록에 쓰인 모든 목표 이름의 뜻과, 회차마다 '정답'이 무엇인지를 한 곳에 정한다.

12차 채점기(live12.py)는 이름이 a7·a30·m1 꼴일 때만 기간 평균으로 읽고, 모르는 이름은 조용히 '마지막 하루의 가격'으로 채점했다.
여기서는 모르는 이름을 만나면 멈춘다. 새 회차가 새 이름을 쓰면 이 표에 먼저 적어야 한다.

spec(회차, 이름, 관측일, 적힌 시작, 적힌 끝) -> Spec(kind, start, end, days)
  point     목표일(쉬는 날이면 사흘 안의 첫 조사일)의 가격          mean   기간 안 조사일 가격의 평균
  month     달력 한 달의 평균                                    week   부분육 한 주(월~일)의 공표값
  direction 목표일 가격이 기준일보다 3% 넘게 올랐나·내렸나·그대로    shock  기간 안에 한 번이라도 문턱을 넘었나(2차)
  jump      목표일 가격이 기준일보다 문턱 넘게 움직였나(12차)       flow   앞으로 며칠의 영업일당 물량(12차), retail 소매가 30일 평균
  total     그달의 물량(11차 도축·수입·재고·소비)                 part_pct 부분육 월 가격의 기준 달 대비 변화율(2차)

정답 가격의 정의(basis)
  geo5      5개 도시 로그 가격의 평균(기하 평균). 2·3차 일별 연구가 배운 정의
  arith5    5개 도시 가격의 산술 평균(aT 공식 집계와 같은 방식), 주 품종 하나. 4차 일별, 7차 일별, 8~12차
  official  산술 평균 + 그 달의 조사 품종 규칙(사과 8월 쓰가루·9~10월 홍로, 배 8월 원황). 4~7차의 월평균
  auction   축산물품질평가원 경락가(한우 거세, 돼지 탕박. 등외·제주 제외). 모든 회차가 같다
  parts     다봄 부분육 도매가 공표값
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

D = pd.Timedelta(days=1)
WAIT = {"point": 4, "mean": 4, "month": 4, "week": 10, "direction": 4, "shock": 4, "jump": 4, "flow": 7, "retail": 7, "total": 45, "part_pct": 11}
CUT_MONTH_WAIT = 11


class UnknownTarget(ValueError):
    """이름표에 없는 목표. 짐작해서 채점하지 않는다."""


@dataclass(frozen=True)
class Spec:
    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    days: int | None          # 이름이 말하는 기간(관측일에서 센 날수). 달 단위는 None
    arg: str = ""

    @property
    def ready(self) -> pd.Timestamp:
        return self.end + WAIT[self.kind] * D


def _month(p: pd.Period, kind: str = "month", arg: str = "") -> Spec:
    return Spec(kind, p.start_time.normalize(), p.end_time.normalize(), None, arg)


POINT = re.compile(r"(?:d|D|target_day_)(\d+)$")
MEAN = re.compile(r"(?:a|avg)(\d+)$|next_(\d+)day_average$")
AHEAD = re.compile(r"(?:m|M\+|month_)(\d+)$")
NAMED = {"current_month": 0, "next_calendar_month": 1, "next_month": 1}
FIXED = re.compile(r"(?:month:)?(\d{4}-\d{2})$")


def spec(name: str | None, observed, start=None, end=None, rnd: str = "") -> Spec:
    """observed: 마지막 관측일. start·end: 기록에 적힌 기간(있으면 이것이 목표다. 이름은 하루인지 평균인지를 정한다)."""
    o, a, b = (pd.Timestamp(str(x)[:10]) if x not in (None, "", "None") and x == x else pd.NaT for x in (observed, start, end))
    n = "" if name in (None, "None") else str(name)
    if m := POINT.match(n):
        h = int(m[1])
        t = b if pd.notna(b) else o + h * D
        return Spec("point", t, t, h)
    if m := MEAN.match(n):
        h = int(m[1] or m[2])
        t = b if pd.notna(b) else o + h * D
        s = a if pd.notna(a) and a < t else t - (h - 1) * D          # 2차는 시작을 적지 않았다
        return Spec("mean", s, t, h)
    if n in NAMED or AHEAD.match(n):
        k = NAMED[n] if n in NAMED else int(AHEAD.match(n)[1])
        p = b.to_period("M") if pd.notna(b) else o.to_period("M") + k
        return _month(p)
    if m := FIXED.match(n):
        return _month(pd.Period(m[1], "M"))
    if n == "" and pd.notna(a) and pd.notna(b) and a == a.to_period("M").start_time and b == b.to_period("M").end_time.normalize():
        return _month(b.to_period("M"))                                # 5차: 이름 없이 달의 시작과 끝만 적었다
    if n == "" and pd.notna(a) and pd.notna(b) and a < b and b == b.to_period("M").end_time.normalize():
        return Spec("mean", a, b, None)                                 # 5차: 이번 달 남은 기간의 평균
    if re.match(r"w(7|14|30)$", n):
        return Spec("week", a, b, int(n[1:]))
    if m := re.match(r"direction_d(\d+)$", n):
        return Spec("direction", o + int(m[1]) * D, o + int(m[1]) * D, int(m[1]))
    if m := re.match(r"shock_(up|down)(\d+)$", n):
        return Spec("shock", o + D, o + int(m[2]) * D, int(m[2]), m[1])
    if m := re.match(r"alarm(\d+)$", n):                             # 13차: 기간 안에 한 번이라도
        return Spec("shock", o + D, o + int(m[1]) * D, int(m[1]), "in")
    if m := re.match(r"risk(\d+)$", n):
        return Spec("jump", b, b, int(m[1]))
    if m := re.match(r"b(\d+)$", n):
        return Spec("flow", o + D, o + int(m[1]) * D, int(m[1]))
    raise UnknownTarget(f"{rnd}: 목표 이름 '{name}'의 뜻이 정해져 있지 않다")


def basis(rnd: str, kind: str, series: str) -> str:
    r = int(re.match(r"R(\d+)", rnd)[1])
    if series.startswith("pork_cut:"):
        return "parts"
    if series in ("beef", "pork"):
        return "auction"
    if r <= 3:
        return "geo5"
    if kind == "month" and r <= 7:
        return "official"
    return "arith5"


def old12_span(target: str) -> bool:
    """12차 채점기가 이 이름을 기간 평균으로 읽었는가(고치기 전 규칙 그대로. 비교용)."""
    return target in ("a7", "a30", "avg7", "avg30") or bool(re.match(r"m\d|next_month|\d{4}-\d{2}", target))
