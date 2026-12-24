"""이번 달 평균 도매가: 지금 화면 값과, 조사된 날을 더하고 남은 날을 최근 가격으로 채운 값을 과거에 견준다.

    python scripts/compare_month_so_far.py --data-dir data            # 약 3분

기준일(8·15·22·28일)마다 그날까지의 일별 가격만 쓴다. 정답은 뒤에 나온 aT 월평균이다.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import weekly
from farmprice.model.panel import build_panel, load_raw

FIRST = pd.Period("2016-12", freq="M")


def crop_rows(panel: pd.DataFrame, data_dir: Path, item: str) -> list[dict]:
    model = fc.CropModel(panel, item, "wholesale")
    day = weekly.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    moves = {on: weekly.recent_moves(day, on) for on in weekly.DAYS}
    rows = []
    for cut in model.prices.index[model.prices.index >= FIRST]:
        month = cut + 1
        if month not in model.prices.index:
            continue
        try:
            p = model.predict(month.year, cut)
        except (ValueError, KeyError):
            continue
        for on in weekly.DAYS:
            new = weekly.month_so_far(day, date(month.year, month.month, on))
            if new is None:
                continue
            move = moves[on].get(cut)  # 그 주에 조사가 없었으면 화면은 월초 예측 그대로다
            now = p.log_current.iloc[0] + (move or 0)
            start = p.log_price if move is None else fc.restart(p, item, cut, now)
            old = fc.keep_near(p, start, now)[p.h == 1].iloc[0]
            rows.append({"item": item, "month": month, "on": on, "actual": model.prices[month], "old": old, "new": new})
    return rows


def fruit_rows(data_dir: Path, item: str) -> list[dict]:
    f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
    f.settled = True
    raw = fr.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    day, method = raw.rename(columns={"city": "key"}), fr.METHOD[item]
    recent = {on: fr.recent_price(raw, on) for on in weekly.DAYS} if item in fr.WEEKLY else {}
    rows = []
    for cut in f.prices.index[f.prices.index >= FIRST]:
        month = cut + 1
        if month not in f.prices.index:
            continue
        for on in weekly.DAYS:
            now = recent[on].get(month) if recent else None  # 최근 7일에 조사가 없었으면 화면은 월초 예측 그대로다
            new = weekly.month_so_far(day, date(month.year, month.month, on))
            if new is None:
                continue
            try:
                p = f.predict(month.year, cut, (method,)) if now is None else fr.weekly_predict(f, month.year, cut, now, method)
            except (ValueError, KeyError, IndexError):
                continue
            rows.append({"item": item, "month": month, "on": on, "actual": f.prices[month], "old": p[method].iloc[0], "new": new})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    panel = build_panel(args.data_dir, weather=False)
    d = pd.DataFrame(crop_rows(panel, args.data_dir, "onion") + crop_rows(panel, args.data_dir, "garlic")
                     + fruit_rows(args.data_dir, "apple") + fruit_rows(args.data_dir, "pear"))
    for c in ("old", "new"):
        d[f"{c}_ape"] = 100 * np.abs(np.expm1(d[c] - d.actual))
    d["period"] = np.where(d.month.dt.year >= 2022, "2022~2026", "2017~2021")
    d["better"] = d.new_ape < d.old_ape
    if args.out:
        d.to_csv(args.out, index=False)
    show = lambda keys: d.groupby(keys).agg(n=("old_ape", "size"), old=("old_ape", "mean"), new=("new_ape", "mean"), better=("better", "mean")).round(2)  # noqa: E731
    print(show(["item", "period"]).to_string(), show(["item", "on"]).to_string(), sep="\n\n")
    year = d.assign(year=d.month.dt.year).groupby(["item", "year"])[["old_ape", "new_ape"]].mean()
    print("\n해마다 나아진 해 수:", (year.new_ape < year.old_ape).groupby("item").agg(["sum", "size"]).to_dict("index"))


if __name__ == "__main__":
    main()
