"""H5: 6차와 같은 가상 가게에 7차 예측으로 살 양을 정하는 구매 모의.

    python scripts/research/r7/buy7.py --data-dir data --out out/r7     # 약 1분. purchase7.csv

값은 경락가·도매가이고 가게의 실제 매입가가 아니다. 보관비·폐기·배송·품절 손실은 6차의 가정값(buy6.ASSUME) 그대로이며 실측이 아니다.
결정은 그날 저녁까지의 가격과 예측으로 하고 값은 다음 거래일 가격으로 치른다(6차 simulate를 고치지 않고 쓴다).
새 규칙: 예측한 앞 7일(보관 10일) 또는 30일(보관 21·45일) 평균이 최근 3일 평균보다 보관 비용 넘게 높으면 가득 채우고, 낮으면 최소로 산다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X
from buy6 import ASSUME, INTEREST, foresight, simulate

ITEMS = ("pork", "beef", "onion", "pear")
PERIODS = {"2017-2021": ("2017-01", "2021-12"), "2022~": ("2022-01", "2026-11"), "전체": ("2017-01", "2026-11")}
HORIZON = {"냉장 10일": ("avg7", 4.0), "냉장 21일": ("avg30", 15.5), "냉동 45일": ("avg30", 15.5)}


def table(job: tuple) -> pd.DataFrame:
    item, data_dir, out = job
    d = X.days(data_dir, item)
    cal = pd.date_range("2017-01-01", d.index[-1], freq="D")
    level = np.exp(d.x)
    g = pd.DataFrame({"price": level.reindex(cal, method="ffill"), "ma3": np.log(level.rolling(3).mean()).reindex(cal, method="ffill")}, index=cal)
    trade = cal.isin(d.index)
    day = pd.read_parquet(out / "day7_pred.parquet")
    day = day[day["item"] == item]
    for t in ("avg7", "avg30"):
        q = day[day.target == t].set_index("date")
        g[f"r7_{t}"], g[f"last_{t}"] = q.r7_stack.reindex(cal, method="ffill", limit=5), q.ma7.reindex(cal, method="ffill", limit=5)
    m = pd.read_parquet(out / "mon7_pred.parquet")
    m = m[(m["item"] == item) & (m.k == 1)].set_index("origin")
    g["oper"], g["r7_month"] = m.base.reindex(cal), m.r7_served.reindex(cal)
    left = np.flatnonzero(trade)
    arrive = lambda t: left[min(np.searchsorted(left, t, side="right"), len(left) - 1)]  # noqa: E731
    g["cover_day"] = [max(1, arrive(t + 1) - t - 1) for t in range(len(g))]
    g["cover_week"] = [max(1, arrive(t + 7) - t - 1) for t in range(len(g))]
    to_mid = (cal.days_in_month - cal.day + 15).to_numpy(float)
    price, month, rows = g.price.to_numpy(), cal.to_period("M").astype(str), []
    for scenario, a in ASSUME.items():
        cap = a["cap"]
        low = np.minimum(g.cover_day.to_numpy(float), cap)
        keep = np.where(cal.dayofweek == 0, g.cover_week, -1.0)
        keep = np.maximum(keep, np.where(g.cover_day > 1, low, -1))
        carry = a["hold"] + INTEREST + a["waste"] + a["shrink"] + a["quality"] * max(0, cap - a["fresh"]) / cap / cap
        name, mid = HORIZON[scenario]
        rule = lambda x: np.where(np.isnan(x), keep, np.where(x > carry, cap, np.where(x < 0, low, keep))).astype(float)  # noqa: E731, B023
        plans = {"1 매일 구매": low.astype(float), "2 주 1회 구매": keep.astype(float),
                 "3 운영 다음 달 예측 기반": rule(((g.oper - g.ma3) / np.clip(to_mid, 10, None)).to_numpy()),
                 "4 7차 다음 달 예측 기반": rule(((g.r7_month - g.ma3) / np.clip(to_mid, 10, None)).to_numpy()),
                 "5 7차 단기 예측 기반": rule(((g[f"r7_{name}"] - g.ma3) / mid).to_numpy()),
                 "6 최근 7일 평균 기반(예측 없음)": rule(((g[f"last_{name}"] - g.ma3) / mid).to_numpy())}
        cost = {k: simulate(cal, price, trade, v, a) for k, v in plans.items()}
        cost["Z 답을 미리 앎(이론)"] = (foresight(price, trade, a), 0, 0)
        by = {k: pd.Series(v[0] / price.mean(), cal).groupby(month).mean() for k, v in cost.items()}
        for period, (lo, hi) in PERIODS.items():
            use = (by["2 주 1회 구매"].index >= lo) & (by["2 주 1회 구매"].index <= hi)
            block = np.arange(use.sum()) // 3  # 석 달 묶음 재표본
            blocks = block.max() + 1
            pick = np.random.default_rng(0).integers(0, blocks, (2000, blocks))
            sums = {k: pd.Series(v[use].to_numpy()).groupby(block).sum().to_numpy() for k, v in by.items()}
            for k, v in by.items():
                r = {"item": item, "scenario": scenario, "period": period, "strategy": k, "months": int(use.sum()), "relative_cost": v[use].mean(), "orders_all": cost[k][1], "short_days_all": cost[k][2]}
                for ref, tag in (("2 주 1회 구매", "weekly"), ("3 운영 다음 달 예측 기반", "oper")):
                    s = 1 - sums[k][pick].sum(axis=1) / sums[ref][pick].sum(axis=1)
                    r |= {f"saving_vs_{tag}_pct": (1 - v[use].sum() / by[ref][use].sum()) * 100, f"vs_{tag}_low": np.quantile(s, 0.05) * 100, f"vs_{tag}_high": np.quantile(s, 0.95) * 100}
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(4) as pool:
        t = pd.concat(pool.map(table, [(i, args.data_dir, args.out) for i in ITEMS]), ignore_index=True)
    t.round(4).to_csv(args.out / "purchase7.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(t[t.period == "2022~"].pivot_table(index=["item", "scenario"], columns="strategy", values="saving_vs_weekly_pct").round(2).to_string())


if __name__ == "__main__":
    main()
