"""저장 모의실험: 가격만으로 재고를 되찾을 수 있는가, 재고를 알면 다음 달 가격이 더 잘 맞는가.

    python scripts/research/r4/storage_sim.py --out data/processed/research-r4   # 몇 초

한 해에 한 번 수확해 12달에 나눠 파는 작물이다. 달마다 역수요 P = D(t) · q^(−1/η), 저장업자는 남은 달의 기대 가격이
보유 비용만큼만 오르도록 재고를 나눠 푼다(탄력성이 같은 역수요에서 이 배분은 정확히 풀린다). 수요 D(t)는 저장업자만 알고
연구자는 가격만 본다. 값은 실제 가격으로 맞추지 않은 가정이다. 재고가 바닥나는 국면은 넣지 않았다.
차익이 늘 없어진다고 가정했으므로 '재고를 알아도 다음 달 움직임이 더 맞지 않는다'는 가정에서 바로 나오는 결과다. 실제 시장의 증거로 쓰지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

YEARS, MONTHS, CARRY, ETA = 4000, 12, 0.03, 0.4  # 달마다 보유 비용 3%, 수요 탄력성 0.4


def simulate(harvest_sd: float, demand_sd: float, persistence: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    harvest = np.exp(rng.normal(0, harvest_sd, YEARS))
    stock, demand, rows = harvest.copy(), rng.normal(0, demand_sd, YEARS), []
    for t in range(MONTHS):
        left = MONTHS - t
        # 남은 달 k의 기대 수요는 persistence^k로 줄어든다. 기대 가격이 (1+c)^k로 오르게 하는 배분
        weight = np.array([np.exp(ETA * (demand * persistence**k - k * np.log1p(CARRY))) for k in range(left)])
        sold = stock * weight[0] / weight.sum(axis=0)
        price = demand - np.log(sold) / ETA
        rows.append(pd.DataFrame({"year": range(YEARS), "t": t, "price": price, "stock": np.log(stock), "harvest": np.log(harvest), "demand": demand}))
        stock = np.maximum(stock - sold, 1e-9)
        demand = persistence * demand + rng.normal(0, demand_sd * np.sqrt(1 - persistence**2), YEARS)
    return pd.concat(rows, ignore_index=True)


def fit_r2(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> float:
    a = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(a[train], y[train], rcond=None)[0]
    e = y[~train] - a[~train] @ beta
    return 1 - e.var() / y[~train].var()


def table() -> pd.DataFrame:
    rows = []
    for name, h, d in (("수확만 흔들림", 0.15, 0.001), ("수확 큼, 수요 작음", 0.15, 0.1), ("비슷함", 0.15, 0.375), ("수요 큼", 0.15, 0.75)):
        s = simulate(h, d, 0.9).sort_values(["year", "t"], ignore_index=True)
        g = s.groupby("year").price
        s["lag1"], s["lag2"], s["next"] = g.shift(1), g.shift(2), g.shift(-1)
        q = s[(s.t >= 2) & (s.t <= 9)].dropna()
        train = (q.year < YEARS // 2).to_numpy()
        time = pd.get_dummies(q.t, drop_first=True).to_numpy(float)
        prices = np.column_stack([q[["price", "lag1", "lag2"]], time])
        move = (q.next - q.price).to_numpy()
        within = q.stock - q.groupby("t").stock.transform("mean")
        rows.append({"scenario": name, "harvest_sd": h, "demand_sd": d, "r2_stock_from_price": fit_r2(prices, within.to_numpy(), train),
                     "r2_next_move_price_only": fit_r2(prices, move, train), "r2_next_move_with_stock": fit_r2(np.column_stack([prices, q.stock]), move, train)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    t = table()
    t.round(3).to_csv(parser.parse_args().out / "storage_sim.csv", index=False)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
