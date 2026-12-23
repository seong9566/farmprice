"""사과·배 도매가 예측 방식을 과거 자료로 시험한다. 규칙은 docs/fruit.md.

    python scripts/compare_fruit.py --data-dir data --out data/processed/fruit

가격은 세 가지다: wholesale·retail은 aT 조사 중도매가·소매가(raw/monthly_price), auction은 가락시장 경락가
(events/fruit_price.csv). 재배면적·생산량·월보 전망은 src/farmprice/model/fruit_supply.csv와 KOSIS 원본에서 읽는다.
예측 방법은 src/farmprice/model/fruit.py에 있다.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model.forecast import ym
from farmprice.model.fruit import (
    AT_KIND, ITEMS, METHODS, SCORE_FROM, SIMPLE, Fruit, backtest, load_prices, load_supply, width,
)

MARKETS = (*AT_KIND, "auction")
SELECT, CONFIRM = (SCORE_FROM, 2021), (2022, 2026)
STAGES = {"1~3개월": (1, 3), "4~6개월": (4, 6), "7개월 이상": (7, 99)}
KEY = ["item", "market"]
BASE = "onion_rule"


def load_fruit(data_dir: Path, item: str, market: str) -> Fruit:
    if market == "auction":
        price = pd.read_csv(data_dir / "events" / "fruit_price.csv").query("item == @item")
        prices = price.krw_per_kg.astype(float).set_axis(pd.PeriodIndex(price.month, freq="M")).sort_index()
    else:
        prices = load_prices(data_dir, item, market)
    return Fruit(prices, load_supply(data_dir, item), item, market)


def errors(tested: pd.DataFrame) -> pd.DataFrame:
    out = tested[["item", "market", "year", "cut", "month", "h", "stored"]].copy()
    for m in METHODS:
        out[m] = (np.exp(tested[m] - tested.actual) - 1).abs() * 100
    out["stage"] = [next(k for k, (a, b) in STAGES.items() if a <= h <= b) for h in out.h]
    return out[(out.year >= SELECT[0]) & (out.month.dt.year == out.year)]


def staged(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """1~3, 4~6, 7개월 이상의 평균을 똑같은 비중으로 평균한 오차율(%)."""
    return err.groupby([*by, "stage"])[list(METHODS)].mean().groupby(level=by).mean()


def choose(err: pd.DataFrame) -> pd.DataFrame:
    err = err.assign(period=np.where(err.year <= SELECT[1], "select", "confirm"))
    total, yearly = staged(err, [*KEY, "period"]), staged(err, [*KEY, "year"])
    rows = []
    for item, market in product(ITEMS, MARKETS):
        s, c = total.loc[(item, market, "select")], total.loc[(item, market, "confirm")]
        y = yearly.loc[(item, market)].loc[CONFIRM[0]:]
        best = s.idxmin()
        changed = c[BASE] - c[best] >= 0.3 and (y[best] < y[BASE]).sum() >= 4
        final = best if changed else BASE
        simple = s[list(SIMPLE)].idxmin()
        rows.append({"item": item, "market": market, "challenger": best, "challenger_confirm": c[best], "base_confirm": c[BASE],
                     "better_years": int((y[best] < y[BASE]).sum()), "final": final, "final_select": s[final],
                     "final_confirm": c[final], "simple": simple, "simple_confirm": c[simple],
                     "beats_simple": bool(c[simple] - c[final] >= 0.3 and (y[final] < y[simple]).sum() >= 4),
                     "beats_simple_years": int((y[final] < y[simple]).sum())})
    return pd.DataFrame(rows)


def coverage(tested: pd.DataFrame, method: str, quantile: float = 0.8) -> float:
    """앞선 해로만 폭을 구했을 때 실제 가격이 들어온 비율(%)."""
    hits = []
    for year in range(SELECT[0], CONFIRM[1] + 1):
        w, d = width(tested[tested.year < year], method, quantile), tested[tested.year == year]
        limit = np.array([w[k] for k in zip(d.stored, d.h > 3)])
        hits.extend((d[method] - d.actual).abs().to_numpy() <= limit)
    return float(np.mean(hits) * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fruits = {k: load_fruit(args.data_dir, *k) for k in product(ITEMS, MARKETS)}
    tested = pd.concat([backtest(f, CONFIRM[1]) for f in fruits.values()], ignore_index=True)
    err = errors(tested)
    period = np.where(err.year <= SELECT[1], "select", "confirm")
    tables = {"total": staged(err.assign(period=period), [*KEY, "period"]),
              "by_year": staged(err, [*KEY, "year"])}
    key = {"12월 초": 11, "8월 초": 7}
    moments = [err[err.cut.dt.month == m].assign(origin=k) for k, m in key.items()]
    tables["by_origin"] = (pd.concat(moments).assign(part=lambda d: np.where(d.stored, "저장분", "햇과일"))
                           .groupby([*KEY, "origin", "part"])[list(METHODS)].mean())
    chosen = choose(err)
    by_key = dict(list(tested.groupby(KEY)))
    chosen["coverage80"] = [coverage(by_key[r["item"], r.market], r.final) for _, r in chosen.iterrows()]
    frames = []
    for _, r in chosen.iterrows():
        t = by_key[r["item"], r.market]
        f = fruits[r["item"], r.market].predict(CONFIRM[1] + 1, ym(CONFIRM[1], 11))
        w = width(t, r["final"])
        shift = np.array([w[k] for k in zip(f.stored, f.h > 3)])
        for c, d in (("mid", 0), ("low", -shift), ("high", shift)):
            f[c] = (np.exp(f[r["final"]] + d) / 10).round().astype(int) * 10
        frames.append(f[["item", "market", "month", "stored", "mid", "low", "high"]])
    tables["forecast_2027"] = pd.concat(frames).set_index([*KEY, "month"])
    tables["chosen"] = chosen.set_index(KEY)
    for name, t in tables.items():
        t.round(2).to_csv(args.out / f"{name}.csv")
        print(f"\n## {name}\n{t.round(1).to_string()}")


if __name__ == "__main__":
    main()
