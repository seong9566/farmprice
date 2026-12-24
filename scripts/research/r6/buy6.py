"""R6-BUY: 날마다 살 양을 정하는 가상 가게의 구매 모의와, 5차 구매 코드의 시점 결함 수정 전후 비교.

    python scripts/research/r6/buy6.py --out out/r6      # 약 1분. purchase_simulations.csv, purchase_fix.csv

값은 경락가(도매시장 경매 값)이고 정육점 매입가가 아니다. 실제 매입 단가·운임·폐기 기록이 없어 비용은 모두 가정(ASSUME)이다. 결과는 실측 절감액이 아니다.
독립 감사 뒤에 주말 재고, 주문 단위 올림, 계절 규칙을 고친 판이다(R5_EXTERNAL_REVIEW_FIXES.md·INDEPENDENT_AUDIT.md).
결정은 그날까지의 가격과 예측으로 하고, 값은 다음 거래일 경락가로 치른다. 과거 평균 오차는 정답 공개일(known_at)이 결정일 이전인 것만 쓴다.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

INTEREST = 0.06 / 365
# 하루 사용량을 1로 둔 가정. cap·safety는 며칠치, 나머지는 물건값에 대한 비율(하루), delivery는 배송 한 번이 하루치 물건값의 몇 배인지, fresh일치를 넘겨 한 번에 사면 얼린 몫만큼 quality 손실
ASSUME = {
    "냉장 10일": {"cap": 10, "hold": 0.0005, "waste": 0.0010, "shrink": 0.0005, "quality": 0.0, "delivery": 0.05, "short": 0.20, "unit": 1, "fresh": 10},
    "냉장 21일": {"cap": 21, "hold": 0.0005, "waste": 0.0010, "shrink": 0.0005, "quality": 0.0, "delivery": 0.05, "short": 0.20, "unit": 1, "fresh": 21},
    "냉동 45일": {"cap": 45, "hold": 0.0008, "waste": 0.0002, "shrink": 0.0002, "quality": 0.03, "delivery": 0.05, "short": 0.20, "unit": 5, "fresh": 10},
}
FORECAST = {"9 운영 예측 기반": "oper", "10 5차 mtd_05 기반": "mtd_05", "11 6차 적응형 기반": "adapt_smooth", "11b 6차 Fixed Share 기반": "fixed_share", "11c 마지막 가격 절반 보정 기반": "S_last", "12 계절 규칙": "season_path"}
PERIODS = {"2013-2016": ("2013-01", "2016-12"), "2017-2022.07": ("2017-01", "2022-07"), "2022.08~": ("2022-08", "2026-12"), "전체": ("2013-01", "2026-12")}


def published_mae(g: pd.DataFrame, col: str) -> np.ndarray:
    """결정일마다, 그날까지 정답이 공개된 목표 달들의 평균 절대 오차(달마다 한 표본)."""
    e = (g.actual - g[col]).abs().groupby(g.goal).mean().dropna()
    known = g.drop_duplicates("goal").set_index("goal").known_at.reindex(e.index)
    order = np.argsort(known.to_numpy())
    run = np.cumsum(e.to_numpy()[order]) / np.arange(1, len(e) + 1)
    at = np.searchsorted(known.to_numpy()[order], g.origin.to_numpy(), side="right") - 1
    return np.where(at >= 11, run[np.clip(at, 0, None)], np.inf)


def simulate(days: pd.DatetimeIndex, price: np.ndarray, trade: np.ndarray, target: np.ndarray, a: dict) -> tuple[np.ndarray, int, int]:
    """target[t]는 t일 저녁에 정한 목표 재고(며칠치, -1이면 주문 안 함). 다음 거래일 값으로 사서 그날부터 쓴다. 날마다 쓴 몫의 비용."""
    stock, value, cost, order, orders, short = 0.0, 0.0, np.zeros(len(days)), 0.0, 0, 0
    daily = a["hold"] + INTEREST + a["waste"] + a["shrink"]
    for t in range(len(days)):
        if trade[t] and order > 0:
            value += order * price[t] * (1 + a["quality"] * max(0.0, order - a["fresh"]) / order) + a["delivery"] * price[t]
            stock, order, orders = stock + order, 0.0, orders + 1
        if stock >= 1:
            cost[t] = value / stock
            value -= cost[t]
            stock -= 1
        else:  # 모자라면 그날 값에 품절 손실을 얹는다
            cost[t], short = price[t] * (1 + a["short"]), short + 1
        cost[t] += value * daily
        if target[t] >= 0:
            need = min(target[t], a["cap"]) - stock
            order = np.ceil(need / a["unit"] - 1e-9) * a["unit"] if need > 0 else 0.0  # 주문 단위로 올림하되 보관 한도를 넘기지 않는다
            if stock + order > a["cap"]:
                order = max(0.0, np.floor((a["cap"] - stock) / a["unit"]) * a["unit"])
    return cost, orders, short


def targets(g: pd.DataFrame, a: dict) -> dict[str, np.ndarray]:
    """전략마다 날마다의 목표 재고. cover_day·cover_week는 다음 주문(내일 저녁·다음 주 저녁)이 들어오기 전날까지 쓸 양이라 주말과 휴일을 버틴다."""
    d, cap = g.index, a["cap"]
    low = np.minimum(g.cover_day.to_numpy(float), cap)
    keep = np.where(d.dayofweek == 0, g.cover_week, -1.0)
    keep = np.maximum(keep, np.where(g.cover_day > 1, low, -1))
    carry = a["hold"] + INTEREST + a["waste"] + a["shrink"] + a["quality"] * max(0, cap - a["fresh"]) / cap / cap
    out = {"1 매일 구매": low, "2 주 1회 구매": keep, "3 월초 일괄 구매": np.where(d.day == 1, cap, keep), "4 월중 분할 구매": np.where(np.isin(d.day, (1, 11, 21)), min(cap, 11), keep)}
    drift = lambda c: ((g[c] - g.ma3) / g.to_goal_mid.clip(lower=10)).to_numpy()
    six = drift("adapt_smooth")
    margin = (published_mae(g, "adapt_smooth") / g.to_goal_mid.clip(lower=10)).to_numpy()
    out["5 하락 예상이면 미룸"] = np.where(six < 0, low, keep)
    out["6 상승 예상이면 미리 삼"] = np.where(six > carry, cap, keep)
    out["7 과거 평균 오차를 넘을 때만"] = np.where(six - margin > carry, cap, np.where(six + margin < 0, low, keep))
    out["8 품절 대비 이틀치 더 둠"] = np.where(six > carry, cap, np.where(six < 0, np.minimum(low + 2, cap), np.maximum(keep, low + 2)))
    for name, c in FORECAST.items():
        x = drift(c)
        out[name] = np.where(x > carry, cap, np.where(x < 0, low, keep))
    return {k: np.where(np.isnan(v), keep, v).astype(float) for k, v in out.items()}


def foresight(price: np.ndarray, trade: np.ndarray, a: dict) -> np.ndarray:
    """답을 미리 아는 이론값: 쓰는 날마다 보관 가능한 기간 안에서 가장 싼 날에 산다(배송비 뺀 아래 끝)."""
    daily, out = a["hold"] + INTEREST + a["waste"] + a["shrink"], np.empty(len(price))
    for t in range(len(price)):
        back = np.arange(max(0, t - a["cap"]), t + 1)
        back = back[trade[back]] if trade[back].any() else back
        out[t] = (price[back] * (1 + daily * (t - back))).min()
    return out


def run(job: tuple) -> pd.DataFrame:
    item, g = job
    rows = []
    g = g.sort_values("origin").drop_duplicates("origin").set_index("origin")
    g["origin"] = g.index
    g["price"] = np.exp(g["last"].ffill())
    trade = (g.date == g.index).to_numpy()
    left = np.flatnonzero(trade)
    arrive = lambda t: left[min(np.searchsorted(left, t, side="right"), len(left) - 1)]
    g["cover_day"] = [max(1, arrive(t + 1) - t - 1) for t in range(len(g))]
    g["cover_week"] = [max(1, arrive(t + 7) - t - 1) for t in range(len(g))]
    g["season_path"] = g.ma3 + g.season - g.oper_now  # 지난달 수준에서 계절만 움직였다고 본 다음 달 - 이번 달
    price, month = g.price.to_numpy(), g.month
    for scenario, a in ASSUME.items():
        t = targets(g, a)
        cost = {k: simulate(g.index, price, trade, v, a) for k, v in t.items()}
        cost["Z 답을 미리 앎(이론)"] = (foresight(price, trade, a), 0, 0)
        by = {k: pd.Series(v[0] / price.mean(), g.index).groupby(month.to_numpy()).mean() for k, v in cost.items()}
        for period, (lo, hi) in PERIODS.items():
            use = (by["2 주 1회 구매"].index >= lo) & (by["2 주 1회 구매"].index <= hi)
            week, oper = by["2 주 1회 구매"][use], by["9 운영 예측 기반"][use]
            rng = np.random.default_rng(0)
            blocks = (len(week) + 2) // 3
            pick = rng.integers(0, blocks, (2000, blocks))
            for k, v in by.items():
                m = v[use]
                block = np.arange(len(m)) // 3  # 석 달 묶음 재표본
                b = [pd.Series(x.to_numpy()).groupby(block).sum().to_numpy() for x in (m, oper)]
                s = 1 - b[0][pick].sum(1) / b[1][pick].sum(1)
                rows.append({"item": item, "scenario": scenario, "period": period, "strategy": k, "months": int(use.sum()), "relative_cost": m.mean(), "saving_vs_weekly_pct": (1 - m.sum() / week.sum()) * 100,
                             "saving_vs_oper_pct": (1 - m.sum() / oper.sum()) * 100, "vs_oper_low": np.quantile(s, 0.05) * 100, "vs_oper_high": np.quantile(s, 0.95) * 100,
                             "worst_month_vs_weekly_pct": ((m / week - 1) * 100).max(), "orders_all": cost[k][1], "short_days_all": cost[k][2]})
    return pd.DataFrame(rows)


def fixed(d: pd.DataFrame) -> pd.DataFrame:
    """5차와 같은 규칙(22일에 다음 달 몫을 지금 살지)을 6차 표본에 쓰고 과거 오차의 시점만 고친 전후. 5차 원본 표본의 전후는 감사 기록에 있다."""
    rows = []
    t = d[(d.k == 1) & (d.on == 22) & d.actual.notna() & d.ma7.notna()].sort_values(["item", "month"])
    for item, g in t.groupby("item"):
        for name, c in {"운영": "oper", "5차": "mtd_05", "6차 적응형": "adapt_smooth"}.items():
            e = (g.actual - g[c]).abs()
            old = e.expanding(24).mean().shift(1).to_numpy()
            new = np.array([e[g.known_at <= o].mean() if (g.known_at <= o).sum() >= 24 else np.nan for o in g.origin])
            for scenario, cost in {"냉장(한 달 2%)": 0.02, "냉동(한 달 4%)": 0.04}.items():
                wait, early, gain = np.exp(g.actual), np.exp(g["last"]) * (1 + cost), (g[c] - g["last"]).to_numpy() - np.log1p(cost)
                r = {"item": item, "forecast": name, "scenario": scenario, "months": len(g)}
                for tag, m in (("old_shift1", old), ("new_known_at", new), ("no_margin", np.zeros(len(g)))):
                    now = gain > np.nan_to_num(m, nan=np.inf)
                    r |= {f"saving_{tag}_pct": (1 - np.where(now, early, wait).sum() / wait.sum()) * 100, f"bought_{tag}": int(now.sum())}
                r["decisions_changed"] = int(((gain > np.nan_to_num(old, nan=np.inf)) != (gain > np.nan_to_num(new, nan=np.inf))).sum())
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = pd.read_parquet(args.out / "scored_holdout.parquet")
    d = d[(d.origin <= d.date.max())]
    with ProcessPoolExecutor() as pool:
        t = pd.concat(pool.map(run, [(i, g) for i, g in d[d.k == 1].groupby("item")]), ignore_index=True)
    t.to_csv(args.out / "purchase_simulations.csv", index=False)
    f = fixed(d)
    f.to_csv(args.out / "purchase_fix.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[t.period.isin(["전체", "2022.08~"])].pivot_table(index=["item", "scenario", "strategy"], columns="period", values=["saving_vs_weekly_pct", "saving_vs_oper_pct", "vs_oper_low", "vs_oper_high"]).round(2).to_string())
    print(f.round(2).to_string())


if __name__ == "__main__":
    main()
