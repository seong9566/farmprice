"""그날 화면에 나왔을 운영 예측(월중 갱신 포함). 3차 operational.py와 같은 계산에 품종이 바뀌는 달을 더한다."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r3"))
import operational as O3  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model import weekly  # noqa: E402
from farmprice.model.panel import build_panel, load_raw  # noqa: E402

by_date = O3.by_date


def fruit(data_dir: Path, item: str) -> list[dict]:
    f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
    f.settled = True
    day = fr.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    recent = {on: fr.recent_price(day, on) for on in weekly.DAYS} if item in fr.WEEKLY else {}
    method, rows = fr.METHOD[item], []
    for cut in f.prices.index[f.prices.index >= O3.FROM]:
        for k in range(O3.AHEAD):
            goal = cut + 1 + k
            shown = fc.first_cut(goal.year) <= cut
            starts = {0: None} | {on: p.get(cut + 1) for on, p in recent.items()}
            for on, now in starts.items():
                if on and now is None:
                    continue
                try:
                    p = f.predict(goal.year, cut, (method,)) if not on else fr.weekly_predict(f, goal.year, cut, now, method)
                    value = p.loc[p.month == goal, method].iloc[0]
                except (ValueError, KeyError, IndexError):
                    continue
                rows.append({"item": item, "month": cut + 1, "on": on, "k": k, "oper": value, "shown": shown})
    return rows


def table(data_dir: Path, first: pd.Period | None = None) -> pd.DataFrame:
    if first is not None:
        O3.FROM = first
    panel = build_panel(data_dir, weather=False)
    return pd.DataFrame(O3.crop(panel, data_dir, "onion") + O3.crop(panel, data_dir, "garlic") + fruit(data_dir, "apple") + fruit(data_dir, "pear"))
