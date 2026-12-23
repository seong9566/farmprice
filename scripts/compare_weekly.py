"""지난달 평균 대신 최근 7일 소매가로 출발하면 예측이 나아지는지 시험한다.

    python scripts/compare_weekly.py --data-dir data --out data/processed/comparison_weekly

예측 시점은 다음 달 8일, 15일, 22일, 28일이다. 지난달까지의 월 가격과 그날까지의 일별 소매가만 안다.
- design: 지금 방식. 지난달 월평균에서 출발한다.
- recent: 최근 7일이 지난달보다 오른 만큼을 지난달 월평균에 더해 이번 달 가격으로 보고 출발한다.
도매가는 소매가가 움직인 만큼 움직였다고 본 것(wholesale)과, 양파·마늘은 도매 일별 가격(region_price)으로 본 것을 따로 채점한다.
생산량은 지난달까지의 예측과 똑같이 쓴다(7월 중순에 7월 말 발표를 미리 쓰지 않는다).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import compare_methods as cm
import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import livestock as ls
from farmprice.model import weekly
from farmprice.model.panel import load_raw

MIN_GAIN, MIN_YEARS = 0.3, 4  # 확인 기간에 이만큼(%p) 이상, 5년 중 이만큼 이상 나아야 통과


def restart(df: pd.DataFrame, item: str, last: pd.Series, move: pd.Series) -> pd.Series:
    """cut 다음 달 가격이 last + move라고 보고 지금 방식의 식을 한 달 뒤에서 다시 시작한다."""
    parts = []
    for cut, g in df.groupby("cut"):
        now = last[cut] + move.get(cut, np.nan)
        if np.isnan(now) or g.h.min() != 1:
            continue
        if item in fc.ITEMS:
            parts.append(fc.restart(g, item, cut, now))
        else:
            parts.append(now + ls.SEASON_WEIGHT[item] * (g.season_move - g.season_move[g.h == 1].iloc[0]))
    return pd.concat(parts).reindex(df.index)


def score(data: cm.Data, item: str, market: str, day: pd.DataFrame) -> pd.DataFrame:
    df = cm.pairs(data, item, market).dropna(subset=["actual", "design"])
    df = df[df.year >= cm.SELECT[0]]
    rows = []
    for on in weekly.DAYS:
        d = df.assign(recent=restart(df, item, data.prices[item, market], weekly.recent_moves(day, on)), day=on)
        rows.append(d.dropna(subset=["recent"]))
    df = pd.concat(rows, ignore_index=True)
    for name in ("design", "recent"):
        df[name] = cm.pct(df[name], df.actual)
    return df[["item", "market", "day", "cut", "month", "year", "h", "design", "recent"]]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """달 거리별 평균을 똑같은 비중으로 평균하고 통과 여부를 정한다."""
    df = df.assign(lead=cm.lead(df.h))
    rows = []
    for (item, market, day), g in df.groupby(["item", "market", "day"]):
        row = {"item": item, "market": market, "day": day}
        for name, (a, b) in (("select", cm.SELECT), ("confirm", cm.CONFIRM)):
            mean = g[g.year.between(a, b)].groupby("lead")[["design", "recent"]].mean().mean()
            row[f"{name}_design"], row[name] = mean.design, mean.recent
        yearly = g[g.year >= cm.CONFIRM[0]].groupby(["year", "lead"])[["design", "recent"]].mean()
        yearly = yearly.groupby("year").mean()
        row["better_years"], row["years"] = int((yearly.recent < yearly.design).sum()), len(yearly)
        row["pass"] = (row["select"] < row["select_design"]
                       and row["confirm_design"] - row["confirm"] >= MIN_GAIN
                       and row["better_years"] >= MIN_YEARS)
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/comparison_weekly"))
    args = parser.parse_args()
    data = cm.Data(args.data_dir)
    tables = []
    for item in ("onion", "garlic", "beef", "pork"):
        day = weekly.daily_retail(load_raw(args.data_dir, "retail_price", item))
        tables += [score(data, item, market, day) for i, market in cm.SERIES if i == item]
        if item in fc.ITEMS:
            own = weekly.daily_wholesale(load_raw(args.data_dir, "region_price", item), item)
            tables.append(score(data, item, "wholesale", own).assign(market="wholesale (도매 일별)"))
    df = pd.concat(tables, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    total = summarize(df)
    total.to_csv(args.out / "total.csv", index=False)
    near = df.groupby(["item", "market", "day", "h"])[["design", "recent"]].mean().round(2)
    near.to_csv(args.out / "by_month.csv")
    print(total.to_string(index=False))
    print(near.loc[(slice(None), slice(None), 15, slice(1, 4)), :].to_string())


if __name__ == "__main__":
    main()
