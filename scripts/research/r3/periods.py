"""예측 기간과 시각의 정의. 3차 연구의 모든 표와 실전 기록이 이 이름을 쓴다(RESEARCH_PLAN_R3.md 4절).

사용자가 말하는 "다음 달"은 달력의 다음 달이고, 월 모델의 단계 h는 마지막으로 발표된 달에서 센 달 수다.
12월 24일에 11월 평균까지 알면 1월은 next_calendar_month이면서 h=2다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

DAY_TARGETS = {"today": 0, "target_day_1": 1, "target_day_3": 3, "target_day_7": 7, "target_day_14": 14, "target_day_30": 30}
AVERAGE_TARGETS = {"next_7day_average": 7, "next_30day_average": 30}
MONTH_TARGETS = {"current_month": 0, "next_calendar_month": 1, "month_2": 2, "month_3": 3, "month_6": 6, "month_12": 12}
TARGETS = (*DAY_TARGETS, *AVERAGE_TARGETS, *MONTH_TARGETS)
R2_NAMES = {"d1": "target_day_1", "d3": "target_day_3", "d7": "target_day_7", "d14": "target_day_14", "d30": "target_day_30",
            "avg7": "next_7day_average", "avg30": "next_30day_average", "next_month": "next_calendar_month"}  # 2차 코드의 이름
MONTHLY_RELEASE_DAY = 3  # 월 평균은 다음 달 초에 나온다. 늦을 때가 있어 채점은 실제로 값이 들어온 뒤에만 한다


@dataclass(frozen=True)
class Period:
    target: str
    start: date
    end: date
    actual_available_at: date  # 이날 전에는 실제 값이 없다(가장 이른 날)

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1


def target_period(origin: date, target: str) -> Period:
    """origin(그날 저녁까지의 자료를 아는 날)에서 본 목표 기간."""
    if target in DAY_TARGETS:
        day = origin + timedelta(days=DAY_TARGETS[target])
        return Period(target, day, day, day + timedelta(days=1))
    if target in AVERAGE_TARGETS:
        start, end = origin + timedelta(days=1), origin + timedelta(days=AVERAGE_TARGETS[target])
        return Period(target, start, end, end + timedelta(days=1))
    if target not in MONTH_TARGETS:
        raise ValueError(f"모르는 예측 대상: {target}")
    month = pd.Period(origin, freq="M") + MONTH_TARGETS[target]
    start, end = month.start_time.date(), month.end_time.date()
    return Period(target, start, end, (month + 1).start_time.date() + timedelta(days=MONTHLY_RELEASE_DAY - 1))


def model_step(last_observed_month: pd.Period, origin: date, target: str) -> int:
    """월 모델의 단계 h. 마지막으로 발표된 달에서 목표 달까지의 달 수."""
    if target not in MONTH_TARGETS:
        raise ValueError("월 목표에만 단계가 있습니다")
    return (pd.Period(origin, freq="M") + MONTH_TARGETS[target] - last_observed_month).n


def user_term(last_observed_month: pd.Period, origin: date, h: int) -> str:
    """월 모델의 h를 사용자가 쓰는 말로 바꾼다. 해당하는 이름이 없으면 'month_k' 꼴로 돌려준다."""
    ahead = (last_observed_month + h - pd.Period(origin, freq="M")).n
    if ahead < 0:
        raise ValueError("이미 지난 달입니다")
    return next((name for name, k in MONTH_TARGETS.items() if k == ahead), f"month_{ahead}")


def data_cutoff(last_observed_month: pd.Period | None, last_observed_day: date | None) -> date:
    """예측이 쓸 수 있었던 자료의 끝. 일별 자료가 있으면 그날, 없으면 마지막 달의 말일."""
    if last_observed_day is not None:
        return last_observed_day
    if last_observed_month is None:
        raise ValueError("자료의 끝을 알 수 없습니다")
    return last_observed_month.end_time.date()


def direction(move: float, flat: float = 0.03) -> str:
    """세 갈래 방향. move는 로그 변화. 정확히 0이거나 ±flat 안이면 보합이다."""
    import math

    if abs(move) <= math.log1p(flat):
        return "flat"
    return "up" if move > 0 else "down"
