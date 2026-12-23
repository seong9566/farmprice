"""지금 운영하는 방식으로 "다음 달 평균"을 예측한다. 단기 후보가 이겨야 할 기준이다.

    python scripts/research/r2/champion.py --data-dir data --out data/processed/research-r2   # short_term.py 다음, 약 2분

그날 화면에 나왔을 값과 같다. 지난달 평균까지 알고, 8·15·22·28일이 지나면 최근 7일 가격에서 다시 시작한다(양파·깐마늘·사과).
배는 매주 갱신을 쓰지 않으므로 지난달 가격으로만 예측한다. `pear_weekly`는 배도 매주 갱신했을 때의 값이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import weekly
from farmprice.model.panel import build_panel, load_raw

FROM = pd.Period("2016-11", freq="M")


def crop(panel: pd.DataFrame, data_dir: Path, item: str) -> dict:
    model = fc.CropModel(panel, item, "wholesale")
    day = weekly.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    moves = {on: weekly.recent_moves(day, on) for on in weekly.DAYS}
    out = {}
    for cut in model.prices.index[model.prices.index >= FROM]:
        goal = cut + 2
        try:
            p = model.predict(goal.year, cut)
        except (ValueError, KeyError):
            continue
        if goal not in set(p.month):
            continue
        at = (p.month == goal).to_numpy()
        out[cut + 1, 0] = p.log_price[at].iloc[0]
        for on in weekly.DAYS:
            move = moves[on].get(cut)
            if move is not None:
                out[cut + 1, on] = fc.restart(p, item, cut, p.log_current.iloc[0] + move)[at].iloc[0]
    return out


def fruit(data_dir: Path, item: str, use_weekly: bool) -> dict:
    f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
    f.settled = True
    day = fr.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    recent = {on: fr.recent_price(day, on) for on in weekly.DAYS} if use_weekly else {}
    method, out = fr.METHOD[item], {}
    for cut in f.prices.index[f.prices.index >= FROM]:
        goal = cut + 2
        pick = lambda p: p.loc[p.month == goal, method].iloc[0]  # noqa: E731, B023
        try:
            out[cut + 1, 0] = pick(f.predict(goal.year, cut, (method,)))
        except (ValueError, KeyError, IndexError):
            continue
        for on, prices in recent.items():
            now = prices.get(cut + 1)
            if now is not None:
                out[cut + 1, on] = pick(fr.weekly_predict(f, goal.year, cut, now, method))
    return out


def by_date(table: dict, days: pd.DatetimeIndex) -> np.ndarray:
    """날짜마다 그날 화면에 나와 있던 예측(로그). 기준일 당일 가격은 그날 저녁부터 안다."""
    out = []
    for d in days:
        month = d.to_period("M")
        out.append(next((table[month, on] for on in (*weekly.DAYS[::-1], 0) if on <= d.day and (month, on) in table), np.nan))
    return np.array(out)


def next_month(data_dir: Path) -> dict[str, dict]:
    panel = build_panel(data_dir, weather=False)
    return {"onion": crop(panel, data_dir, "onion"), "garlic": crop(panel, data_dir, "garlic"),
            "apple": fruit(data_dir, "apple", True), "pear": fruit(data_dir, "pear", False),
            "pear_weekly": fruit(data_dir, "pear", True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = next_month(args.data_dir)
    d = pd.read_parquet(args.out / "short_term.parquet").query("target == 'next_month'")
    parts = []
    for item, g in d.groupby("item"):
        goal = g.date.dt.month % 12 + 1
        g = g.assign(goal=goal, champ=by_date(tables[item], pd.DatetimeIndex(g.date)))
        if item == "pear":
            g["champ_w"] = by_date(tables["pear_weekly"], pd.DatetimeIndex(g.date))
        if item in fr.ITEMS:  # 다른 품종으로 예측하는 달은 후지·신고 가격과 견줄 수 없다
            g = g[goal.map(lambda m: fr.variety_of(item, m) == fr.AT_MAIN[item])]
        parts.append(g)
    pd.concat(parts).to_parquet(args.out / "next_month.parquet")


if __name__ == "__main__":
    main()
