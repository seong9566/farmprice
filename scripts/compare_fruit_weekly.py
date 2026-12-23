"""사과·배 도매가를 매주 최근 7일 가격으로 다시 예측하면 나아지는지 시험한다. 규칙은 docs/error-reduction.md.

    python scripts/compare_fruit_weekly.py --data-dir data --out data/processed/comparison_fruit_weekly

`region_price`의 apple·pear 원본(일별 중도매가)이 필요하다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import fruit as fr
from farmprice.model.forecast import ym
from farmprice.model.panel import load_raw
from farmprice.model.weekly import DAYS

SELECT, CONFIRM = (2017, 2021), (2022, 2026)
MIN_GAIN, MIN_YEARS = 0.3, 4


def predictions(data_dir: Path, item: str, year: int) -> pd.DataFrame:
    fruit = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
    day = fr.daily_wholesale(load_raw(data_dir, "region_price", item), item)
    recent = {on: fr.recent_price(day, on) for on in DAYS}
    method, frames = fr.METHOD[item], []
    for cut in pd.period_range(ym(year - 1, 11), ym(year, 10), freq="M"):
        base = fruit.predict(year, cut, (method,)).rename(columns={method: "design"})
        for on in DAYS:
            now = recent[on].get(cut + 1)
            new = base.design if now is None else fr.restart(fruit, year, cut, now, (method,))[method]
            kept = new.to_numpy() if cut.month != 11 else base.design  # 실제로 쓰는 방식(weekly_predict)
            frames.append(base.assign(day=on, recent=new.to_numpy(), kept=kept, fallback=now is None))
    out = pd.concat(frames, ignore_index=True)
    return out[out.month.dt.year == year].dropna(subset=["actual"])


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows, both = [], ["design", "recent", "kept"]
    for (item, on), g in df.groupby(["item", "day"]):
        yearly = g.groupby(["year", "stage"])[both].mean().groupby("year").mean()
        row = {"item": item, "day": on}
        for name, (a, b) in (("select", SELECT), ("confirm", CONFIRM)):
            mean = g[g.year.between(a, b)].groupby("stage")[both].mean().mean()
            row[f"{name}_design"], row[name], row[f"{name}_kept"] = mean.design, mean.recent, mean.kept
        late = yearly.loc[CONFIRM[0]:]
        row["better_years"] = int((late.recent < late.design).sum())
        row["fallback_cuts"] = g[g.fallback].cut.nunique()
        row["pass"] = (row["select"] < row["select_design"] and row["better_years"] >= MIN_YEARS
                       and row["confirm_design"] - row["confirm"] >= MIN_GAIN)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = list(product(fr.ITEMS, range(SELECT[0], CONFIRM[1] + 1)))
    with ProcessPoolExecutor(args.jobs) as pool:
        df = pd.concat(pool.map(predictions, [args.data_dir] * len(jobs), *zip(*jobs)), ignore_index=True)
    for name in ("design", "recent", "kept"):
        df[name] = (np.exp(df[name] - df.actual) - 1).abs() * 100
    df["stage"] = pd.cut(df.h, [0, 3, 6, 99], labels=["1~3", "4~6", "7~"]).astype(str)
    tables = {"total": summarize(df).set_index(["item", "day"]),
              "by_month": df.groupby(["item", "day", "h"])[["design", "recent", "kept"]].mean(),
              "by_year": df.groupby(["item", "day", "year", "stage"])[["design", "recent", "kept"]].mean()
              .groupby(level=[0, 1, 2]).mean()}
    for name, t in tables.items():
        t.round(2).to_csv(args.out / f"{name}.csv")
    print(tables["total"].round(2).to_string())
    print(tables["by_month"].xs(15, level="day").unstack(0).round(1).to_string())
    print(tables["by_year"].xs(15, level="day").unstack(0).round(1).to_string())


if __name__ == "__main__":
    main()
