"""묶음 B: 12월호의 재고·출하 전망으로 12월 초 고정 예측의 저장분(양파 1~3월, 사과·배 1~7월)을 고친다.

    python scripts/research/r2/krei_december.py --crops crops_predictions.csv --reports-csv krei_reports.csv --out OUT

해마다 앞선 해의 (실제 - 운영 예측) 평균을 재고·출하의 전년 대비로 설명하는 기울기 하나를 0 쪽으로 줄여 배운다.
해마다 값이 하나뿐이라 두 개 이상의 계수를 배우지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LAST_MONTH = {"onion": 3, "apple": 7, "pear": 7}
MIN_PAST = 4


def signal(reports: pd.DataFrame, item: str) -> pd.Series:
    """햇수(예측하는 해)별 12월호의 전년 대비(로그)."""
    r = reports[(reports["item"] == item) & (reports.published_at.dt.month == 12)]
    s = r.stock_yoy if item == "onion" else r.ship_later.fillna(r.ship_now)
    return np.log1p(s / 100).set_axis(r.published_at.dt.year + 1).dropna()


def run(crops: pd.DataFrame, reports: pd.DataFrame, item: str) -> pd.DataFrame:
    d = crops[(crops["item"] == item) & crops.cut.astype(str).str.endswith("-11")].copy()
    d["month"] = pd.PeriodIndex(d.month.astype(str), freq="M")
    d = d[(d.month.dt.month <= LAST_MONTH[item]) & (d.month.dt.year == d.year) & d.actual.notna()]
    s = signal(reports, item)
    miss = (d.actual - d.base).groupby(d.year).mean().dropna()
    d["krei"] = d.base
    for year in sorted(d.year.unique()):
        past = [y for y in miss.index if y < year and y in s.index]
        if len(past) < MIN_PAST or year not in s.index:
            continue
        x, y = s[past].to_numpy(), miss[past].to_numpy()
        slope = (x @ y) / (x @ x + len(past) * 0.05**2)
        d.loc[d.year == year, "krei"] += slope * s[year]
        d.loc[d.year == year, "slope"] = slope
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--reports-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    crops, reports = pd.read_csv(args.crops), pd.read_csv(args.reports_csv, parse_dates=["published_at"])
    parts = []
    for item in LAST_MONTH:
        d = run(crops, reports, item)
        for m in ("base", "krei"):
            d[f"ape_{m}"] = np.abs(np.exp(d[m] - d.actual) - 1) * 100
        parts.append(d)
        y = d.groupby("year")[["ape_base", "ape_krei", "slope"]].mean()
        con = y.loc[2022:2026]
        print(item, "2017~2021", y.loc[2017:2021].mean().round(2).to_dict(), "2022~2026", con.mean().round(2).to_dict(),
              "나아진 해", int((con.ape_krei < con.ape_base - 1e-9).sum()))
        print(y.round(2).T.to_string())
    pd.concat(parts).to_csv(args.out / "krei_december.csv", index=False)


if __name__ == "__main__":
    main()
