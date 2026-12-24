"""그날 화면에 나왔을 운영 예측을 과거 모든 달에 대해 다시 만든다(월중 갱신 포함). 3차 비교의 기준이다.

2차의 champion.py는 다음 달 하나만 만들었다. 여기서는 이번 달부터 석 달 뒤까지(k=0..3) 만들고,
깐마늘의 "가까운 두 달은 현재 가격"(forecast.keep_near) 규칙도 운영과 같게 넣는다.
shown은 그 값이 실제로 화면에 나오는지다(다음 해 예측은 12월 초부터 공개한다).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import weekly
from farmprice.model.panel import build_panel, load_raw

FROM = pd.Period("2012-11", freq="M")
AHEAD = 4  # 이번 달, 다음 달, 두 달 뒤, 석 달 뒤


def crop(panel: pd.DataFrame, data_dir: Path, item: str) -> list[dict]:
    model = fc.CropModel(panel, item, "wholesale")
    day = weekly.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    moves = {on: weekly.recent_moves(day, on) for on in weekly.DAYS}
    rows = []
    for cut in model.prices.index[model.prices.index >= FROM]:
        paths = {}
        for k in range(AHEAD):
            goal = cut + 1 + k
            if goal.year not in paths:
                try:
                    paths[goal.year] = model.predict(goal.year, cut)
                except (ValueError, KeyError):
                    paths[goal.year] = None
            p = paths[goal.year]
            if p is None or goal not in set(p.month):
                continue
            at = (p.month == goal).to_numpy()
            shown = fc.first_cut(goal.year) <= cut
            for on in (0, *weekly.DAYS):
                now = p.log_current.iloc[0]
                value = p.log_price
                if on:
                    move = moves[on].get(cut)
                    if move is None:
                        continue
                    now = now + move
                    value = fc.restart(p, item, cut, now)
                value = fc.keep_near(p, value, now)
                rows.append({"item": item, "month": cut + 1, "on": on, "k": k, "oper": value[at].iloc[0], "shown": shown})
    return rows


def fruit(data_dir: Path, item: str) -> list[dict]:
    f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
    f.settled = True
    day = fr.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    recent = {on: fr.recent_price(day, on) for on in weekly.DAYS} if item in fr.WEEKLY else {}
    method, rows = fr.METHOD[item], []
    for cut in f.prices.index[f.prices.index >= FROM]:
        for k in range(AHEAD):
            goal = cut + 1 + k
            if fr.variety_of(item, goal.month) != fr.AT_MAIN[item]:
                continue  # 다른 품종으로 예측하는 달은 후지·신고 일별 가격과 견줄 수 없다
            pick = lambda p: p.loc[p.month == goal, method].iloc[0]  # noqa: E731, B023
            shown = fc.first_cut(goal.year) <= cut
            try:
                rows.append({"item": item, "month": cut + 1, "on": 0, "k": k, "oper": pick(f.predict(goal.year, cut, (method,))), "shown": shown})
            except (ValueError, KeyError, IndexError):
                continue
            for on, prices in recent.items():
                now = prices.get(cut + 1)
                if now is not None:
                    try:
                        value = pick(fr.weekly_predict(f, goal.year, cut, now, method))
                    except (ValueError, KeyError, IndexError):
                        continue
                    rows.append({"item": item, "month": cut + 1, "on": on, "k": k, "oper": value, "shown": shown})
    return rows


def table(data_dir: Path, first: pd.Period | None = None) -> pd.DataFrame:
    """first를 주면 그 달부터만 만든다(실전 기록처럼 최근 값만 필요할 때)."""
    global FROM
    FROM = first or FROM
    panel = build_panel(data_dir, weather=False)
    rows = crop(panel, data_dir, "onion") + crop(panel, data_dir, "garlic") + fruit(data_dir, "apple") + fruit(data_dir, "pear")
    return pd.DataFrame(rows)


def by_date(t: pd.DataFrame, item: str, k: int, days: pd.DatetimeIndex) -> pd.DataFrame:
    """날짜마다 그날 저녁 화면에 나와 있던 값과 그 값을 만든 기준일(on). 기준일 당일 가격까지 안다고 본다(2차와 같게)."""
    t = t[(t["item"] == item) & (t.k == k)]
    value = {(m, on): (v, s) for m, on, v, s in zip(t.month, t.on, t.oper, t.shown)}
    out = []
    for d in days:
        month = d.to_period("M")
        on = next((on for on in (*weekly.DAYS[::-1], 0) if on <= d.day and (month, on) in value), None)
        out.append((*value[month, on], on) if on is not None else (np.nan, False, -1))
    return pd.DataFrame(out, columns=["oper", "shown", "on"], index=days)
