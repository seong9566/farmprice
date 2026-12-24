"""묶음 E: 예측을 보고 사면 실제로 돈이 덜 드는지, 실제 일별 도매가와 가상 사업자로 따진다.

    python scripts/research/r2/purchase.py --data-dir data --out data/processed/research-r2

사업자의 수요, 창고, 비용은 가상 값이다(BUSINESS, ITEM). 가격만 실제 시장 통계다. 해마다 같은 재고로 시작하고, 해가 끝날 때 남은
재고는 그날 도매가로 되판 것으로 쳐 재고를 털어 비용을 줄인 것처럼 보이지 않게 한다. 살지 말지는 앞 조사일까지의 자료로 정하고
그날 가격으로 산다.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import daily as D
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Business:
    name: str
    daily_kg: float
    room_days: int  # 창고에 넣을 수 있는 양(며칠치)
    delivery: float  # 주문 한 번의 배송·주문 비용(원)
    storage: float  # 원/kg/월
    horizon: int  # 앞당겨 살 때 보는 예측 기간


BUSINESS = (Business("작은 식당", 10, 10, 5_000, 30, 7), Business("식자재 유통", 300, 30, 60_000, 10, 14),
            Business("저장고 도매상", 2_000, 60, 200_000, 10, 30))
ITEM = {"onion": (0.03, 90), "garlic": (0.03, 45), "apple": (0.02, 90), "pear": (0.02, 90)}  # 한 달 감모율, 보관 가능 일수
INTEREST = 0.05
SHORTAGE = 1.3  # 모자라면 그날 도매가의 1.3배로 급히 사 온 것으로 친다
SAFETY, WEEK, BRIDGE = 2, 7, 2
SURE = 0.6
STRATEGIES = {"A": "매주 같은 양", "B": "매일 필요한 만큼", "C": "재고가 줄면 채우기", "D": "오를 확률 60%면 앞당겨 사기",
              "E": "내릴 확률 60%면 미루기", "F": "예상 가격과 보관비로 나눠 사기", "G": "30일 평균과 견줘 사기", "H": "미래를 모두 아는 경우",
              # 계획에 없던 대조군. D의 절감이 예측 덕인지, 그냥 많이 쌓거나 철을 안 덕인지 가른다
              "X1": "늘 가득 채우기", "X2": "같은 달 과거 비율이 60%면 앞당겨 사기"}


def demand(days: pd.DatetimeIndex, mean: float) -> np.ndarray:
    """요일에 따라 다르고 날마다 ±10% 흔들리는 수요. 모든 전략이 같은 값을 받는다."""
    week = np.array([1.0, 1.0, 1.0, 1.05, 1.2, 1.05, 0.7])
    noise = np.random.default_rng(int(days[0].year)).uniform(0.9, 1.1, len(days))
    return mean * week[days.dayofweek] * noise


def order_size(strategy: str, on_hand: float, b: Business, sig: dict, carry: float) -> tuple[float, int]:
    """(목표 재고 일수, 다음에 살 날까지의 일수). 신호가 없는 날은 A와 같이 한 주치를 산다."""
    room = b.room_days
    if strategy == "X1" or (strategy == "D" and sig["up"] >= SURE) or (strategy == "X2" and sig["up_base"] >= SURE):
        return room, WEEK
    if strategy == "E" and sig["down"] >= SURE:
        return SAFETY + BRIDGE, BRIDGE
    if strategy == "F":
        if sig["rise"] > carry:
            return on_hand + max(room - on_hand, 0) / 2, WEEK  # 남은 자리의 절반씩 나눠 산다
        if sig["rise"] < -carry:
            return SAFETY + BRIDGE, BRIDGE
    if strategy == "G":
        if sig["vs_mean"] <= -0.03:
            return room, WEEK
        if sig["vs_mean"] >= 0.03:
            return SAFETY + BRIDGE, BRIDGE
    return min(SAFETY + WEEK, room), WEEK


def simulate(days: pd.DatetimeIndex, price: np.ndarray, open_: np.ndarray, need: np.ndarray, signals: list[dict], strategy: str,
             b: Business, loss: float, life: int) -> dict:
    """하루씩: 감모 → 폐기 → 구매 → 판매. 재고는 먼저 산 것부터 나간다."""
    mean = b.daily_kg
    lots = deque([[SAFETY * mean + WEEK * mean / 2, 0]])  # [kg, 묵은 날]
    start = lots[0][0]
    keep = (1 - loss) ** (1 / 30)
    c = dict.fromkeys(("purchase", "delivery", "storage", "finance", "shortage"), 0.0)
    kg = dict.fromkeys(("bought", "shrunk", "wasted", "sold", "short"), 0.0)
    stock_sum = peak = 0.0
    short_days, next_order, log = 0, 0, np.zeros(len(days))
    for t in range(len(days)):
        for lot in lots:
            kg["shrunk"] += lot[0] * (1 - keep)
            lot[0] *= keep
            lot[1] += 1
        while lots and lots[0][1] > life:
            kg["wasted"] += lots.popleft()[0]
        have = sum(x[0] for x in lots)
        buy = 0.0
        if open_[t]:
            if strategy == "B":
                gap = 1 + int(np.argmax(open_[t + 1:])) if open_[t + 1:].any() else len(days) - t
                buy = max(SAFETY * mean + need[t:t + gap].sum() - have, 0)
            elif strategy == "C":
                buy = min(10, b.room_days) * mean - have if have <= (SAFETY + 1) * mean else 0
            elif t >= next_order or have < need[t] + mean:  # 주문일이거나 바닥나기 전
                carry = (b.storage / price[t] + INTEREST / 12 + loss) * b.horizon / 30 + 0.01  # 묵히는 데 드는 비율
                goal, wait = order_size(strategy, have / mean, b, signals[t], carry)
                buy, next_order = max(goal * mean - have, 0), t + wait
            buy = min(buy, max(b.room_days * mean - have, 0))
        if buy > 0.2 * mean:
            lots.append([buy, 0])
            log[t] = buy
            kg["bought"] += buy
            c["purchase"] += buy * price[t]
            c["delivery"] += b.delivery
        want = need[t]
        while want > 1e-9 and lots:
            take = min(want, lots[0][0])
            lots[0][0] -= take
            want -= take
            if lots[0][0] <= 1e-9:
                lots.popleft()
        kg["sold"] += need[t] - max(want, 0)
        if want > 1e-9:
            kg["short"] += want
            short_days += 1
            c["shortage"] += want * price[t] * SHORTAGE
        have = sum(x[0] for x in lots)
        stock_sum += have
        peak = max(peak, have)
        c["storage"] += have * b.storage / 30
        c["finance"] += have * price[t] * INTEREST / 365
    left = sum(x[0] for x in lots)
    total = sum(c.values()) + start * price[0] - left * price[-1]
    return c | kg | {"start": start, "left": left, "total": total, "mean_stock": stock_sum / len(days), "peak_stock": peak,
                     "short_days": short_days, "days": len(days), "log": log}


def perfect(days: pd.DatetimeIndex, price: np.ndarray, open_: np.ndarray, need: np.ndarray, b: Business, loss: float) -> float:
    """H: 하루치 수요마다 창고 일수 안에서 가장 싸게 살 수 있던 날에 산 비용. 배송비를 빼 실제보다 낮은 이론상 바닥이다."""
    hold = b.storage / 30 + price * INTEREST / 365
    total = 0.0
    for t in range(len(days)):
        s = np.arange(max(0, t - b.room_days), t + 1)
        s = s[open_[s]]
        ago = t - s
        cost = (price[s] + hold[s] * ago) / (1 - loss) ** (ago / 30) if len(s) else np.array([price[t]])
        total += need[t] * cost.min()
    return total


def signals_of(d: pd.DataFrame, item: str, h: int, chance: pd.DataFrame, best: pd.DataFrame, point: pd.DataFrame, pick: pd.DataFrame) -> pd.DataFrame:
    """조사일마다의 신호. 확률과 가격 모델은 2017~2021년에 1등인 것을 쓴다."""
    m = best[(best["item"] == item) & (best.h == h)].model.iloc[0]
    c = chance[(chance["item"] == item) & (chance.h == h) & (chance.model == m)].set_index("date")
    q = pick[(pick["item"] == item) & (pick.target == f"d{h}")]
    name = q.loc[q["select"].idxmin(), "candidate"]
    p = point[(point["item"] == item) & (point.target == f"d{h}")].set_index("date")
    out = pd.DataFrame({"vs_mean": d.price - d.price.rolling("30D").mean()})
    out["up"], out["down"], out["rise"] = c.up, c.down, p[name] - p.now
    out["up_base"] = chance[(chance["item"] == item) & (chance.h == h) & (chance.model == "base")].set_index("date").up
    return out.fillna(0)


def run(data_dir: Path, out: Path, businesses: tuple[Business, ...] = BUSINESS) -> pd.DataFrame:
    chance = pd.read_parquet(out / "direction.parquet").query("band == '3'")
    j = pd.read_csv(out / "judge_D_direction.csv", dtype={"band": str})
    best = j[j.challenger & (j.band == "3")]
    point, pick = pd.read_parquet(out / "short_term.parquet"), pd.read_csv(out / "judge_A.csv")
    rows = []
    for item, (loss, life) in ITEM.items():
        d = D.load(data_dir, item)
        for b in businesses:
            sig = signals_of(d, item, b.horizon, chance, best, point, pick)
            for year in range(2017, 2027):
                mine = d.index[d.index.year == year]
                if item in ("apple", "pear"):  # 후지·신고가 나오는 가장 긴 구간만(품종이 바뀌는 때는 뺀다)
                    cut = np.flatnonzero(np.diff(mine).astype("timedelta64[D]").astype(int) > 14)
                    parts = np.split(np.arange(len(mine)), cut + 1)
                    mine = mine[max(parts, key=len)]
                days = pd.date_range(mine[0], mine[-1])
                price = np.exp(d.price.reindex(days).ffill().to_numpy())
                open_ = days.isin(mine)
                before = sig.shift(1).reindex(days, method="ffill").fillna(0).to_dict("records")  # 앞 조사일까지의 신호
                need = demand(days, b.daily_kg)
                for s in STRATEGIES:
                    r = ({"total": perfect(days, price, open_, need, b, loss)} if s == "H"
                         else simulate(days, price, open_, need, before, s, b, loss, life))
                    r.pop("log", None)
                    rows.append({"item": item, "business": b.name, "year": year, "strategy": s, "need": need.sum(), "span": len(days), **r})
    return pd.DataFrame(rows)


def judge(d: pd.DataFrame) -> pd.DataFrame:
    """확인 기간 총비용이 A보다 1% 이상 낮고 5년 중 4년 나으며 G도 이겨야 예측의 가치로 인정한다."""
    rows = []
    for (item, b), g in d.groupby(["item", "business"], sort=False):
        t = g.pivot(index="year", columns="strategy", values="total")
        sel, con = t.loc[2017:2021], t.loc[2022:2026]
        for s in [x for x in STRATEGIES if x != "A"]:
            save = 1 - con[s].sum() / con.A.sum()
            yearly = 1 - con[s] / con.A
            v = g[(g.strategy == s) & (g.year >= 2022)]
            ok = s in "DEF" and sel[s].sum() < sel.A.sum() and save >= 0.01 and (yearly > 0).sum() >= 4 and con[s].sum() < con.G.sum()
            rows.append({"item": item, "business": b, "strategy": s, "select_saving": 1 - sel[s].sum() / sel.A.sum(), "saving": save,
                         "saving_won_per_year": (con.A - con[s]).mean(), "better_years": int((yearly > 0).sum()), "worst_year": yearly.min(),
                         "worse_years": " ".join(str(y) for y in yearly.index[yearly < 0]),
                         "unit_price": v.purchase.sum() / v.bought.sum() if s != "H" else np.nan,
                         "yearly_purchase": v.purchase.mean(), "turnover": (v.sold / v.mean_stock * 365 / v.days).mean() if s != "H" else np.nan,
                         "mean_stock": v.mean_stock.mean(), "peak_stock": v.peak_stock.max(), "short_day_pct": v.short_days.sum() / v.span.sum() * 100,
                         "waste_pct": (v.wasted.sum() + v.shrunk.sum()) / v.bought.sum() * 100 if s != "H" else np.nan,
                         "decision": "기준" if s not in "DEF" else "PASS" if ok else "REJECT"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = run(args.data_dir, args.out)
    d.to_csv(args.out / "purchase_runs.csv", index=False)
    j = judge(d)
    j.to_csv(args.out / "judge_E.csv", index=False)
    print(j[["item", "business", "strategy", "select_saving", "saving", "better_years", "worst_year", "saving_won_per_year", "short_day_pct",
             "waste_pct", "turnover", "decision"]].round(3).to_string())


if __name__ == "__main__":
    main()
