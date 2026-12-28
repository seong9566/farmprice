"""8차 경제적 가치 모의(가상). 실거래 자료가 아니다.

    python scripts/research/r8/econ8.py --out out/r8      # econ_buy.csv, econ_sell.csv

가격은 도매가(농산물)·경락가(축산)이고 사용자가 그 가격에 사고판다고 가정한다(실제 매입가·수취가와 다르다).

구매자(정육점·음식점·소매점·식자재 유통): 매주 같은 양이 필요하다. 조사일마다 그 주의 첫 조사일에 산다.
  - 매주: 매주 한 주 치를 산다(기준).
  - 평균 규칙(예측 없음): 지금 가격이 최근 30일 평균보다 c 넘게 싸면 두 주 치를 사고 다음 주는 건너뛴다.
  - 계절 규칙(예측 없음): 지난 해들의 같은 시기 7일 움직임(U)이 비용보다 크면 두 주 치.
  - 예측 규칙: g8의 7일 뒤 예상 상승률이 비용보다 크면 두 주 치.
  두 주 치를 사면 둘째 주 몫에 보관비와 감모(품목군별 가정)가 붙는다. 품절은 없다(필요한 주에는 반드시 재고가 있거나 산다).

판매자(농가): 저장할 수 있는 품목만. 조사일마다 한 단위를 가지고 있다고 보고
  - 즉시: 오늘 판다(기준).
  - 계절 규칙: U(30일)가 비용보다 크면 30일 뒤에 판다.
  - 예측 규칙: g8의 30일 뒤 예상 상승률이 비용보다 크면 30일 뒤에 판다.
  30일 보관에는 보관비와 감모가 붙는다.
비교 상대(무예측 규칙)에는 매주 구매와 즉시 판매도 들어간다. 독립 감사 뒤 고친 것: 매주 구매를 상대에 넣고, 두 주 치를 산 다음 주를 실제로 건너뛰게 함.
구간은 달 블록 부트스트랩 90%. 대표 기간(2022-01~2026-11).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "r7"))
from score7 import block_ci

# 한 주 더 보관할 때의 비용(가격 대비 비율): 보관비 + 감모·품질 저하. 근거가 약한 가정이며 보고서에 그대로 적는다
WEEK_COST = {"store": 0.006, "semi": 0.03, "fresh": 0.10, "meat": 0.01}
MONTH_COST = {"store": 0.025}
GROUP = {
    "store": ("onion", "clove", "bulb_daeseo", "potato", "sweetpotato", "rice", "carrot", "apple", "pear", "yangbaechu", "persimmon"),
    "semi": ("baechu", "radish", "daepa", "citrus", "paprika", "tomato", "watermelon", "chamoe", "grape", "aehobak", "pepper_green", "cucumber_dadagi", "cherry"),
    "fresh": ("lettuce_red", "spinach", "jjokpa", "strawberry", "peach"),
    "meat": ("beef", "pork"),
}
HEAD = ("2022-01-01", "2026-11-30")


def buyer(g7: pd.DataFrame, cost: float) -> dict:
    """g7: 한 줄의 d7 표. 주마다 첫 조사일에 결정한다. 두 주 치를 산 다음 주에는 재고로 버티고 사지 않는다."""
    g = g7.dropna(subset=["y", "g8"]).sort_values("date")
    week = g.date.dt.to_period("W")
    g = g[g.date == g.groupby(week).date.transform("min")]
    no = np.array([w.ordinal for w in g.date.dt.to_period("W")])
    p0, p1 = np.exp(g.now_abs.to_numpy()), np.exp((g.now_abs + g.y).to_numpy())  # 이번 주 가격, 다음 주 가격
    n = len(g)
    rules = {"forecast": g.g8.to_numpy() > cost, "season": g.season_full.to_numpy() > cost, "average": g.ma30.to_numpy() > cost, "always": np.ones(n, bool), "weekly": np.zeros(n, bool), "oracle": g.y.to_numpy() > cost}
    out = {"weeks": n}
    block = g.date.dt.to_period("M").astype(str).to_numpy()
    save = {}
    for name, want in rules.items():
        got, stocked = np.zeros(n), None
        for i in range(n):
            if no[i] == stocked:  # 지난주에 산 재고로 버틴다
                continue
            if want[i]:
                got[i] = p1[i] - p0[i] * (1 + cost)
                stocked = no[i] + 1
        save[name] = got / p0.mean() * 100  # 한 주 지출 대비
        out[f"save_{name}_pct"] = save[name].mean()
        out[f"use_{name}_pct"] = (got != 0).mean() * 100
    best = max(("weekly", "season", "average", "always"), key=lambda r: save[r].mean())
    lo, hi = block_ci(block, save["forecast"] - save[best])
    lo0, hi0 = block_ci(block, save["forecast"])
    return out | {"best_no_forecast": best, "extra_vs_best_pp": (save["forecast"] - save[best]).mean(), "extra_ci_low": lo, "extra_ci_high": hi, "vs_weekly_ci_low": lo0, "vs_weekly_ci_high": hi0}


def seller(g30: pd.DataFrame, cost: float) -> dict:
    g = g30.dropna(subset=["y", "g8"]).sort_values("date")
    gain = np.expm1(g.y.to_numpy()) - cost  # 30일 미뤘을 때의 순이득(오늘 가격 대비)
    rules = {"forecast": g.g8.to_numpy() > cost, "season": g.season_full.to_numpy() > cost, "always": np.ones(len(g), bool), "oracle": gain > 0}
    block = g.date.dt.to_period("M").astype(str).to_numpy()
    r = {name: np.where(hold, gain, 0.0) * 100 for name, hold in rules.items()}
    out = {"days": len(g)} | {f"gain_{n}_pct": v.mean() for n, v in r.items()} | {f"hold_{n}_pct": rules[n].mean() * 100 for n in rules}
    r["sell_now"] = np.zeros(len(g))
    best = max(("sell_now", "season", "always"), key=lambda n: r[n].mean())
    lo, hi = block_ci(block, r["forecast"] - r[best])
    lo0, hi0 = block_ci(block, r["forecast"])
    return out | {"best_no_forecast": best, "extra_vs_best_pp": (r["forecast"] - r[best]).mean(), "extra_ci_low": lo, "extra_ci_high": hi, "vs_now_ci_low": lo0, "vs_now_ci_high": hi0}


def run(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(out / "pred8.parquet")
    p = p[(p.date >= HEAD[0]) & (p.date <= HEAD[1])].rename(columns={"now": "now_abs"})
    meta = pd.read_csv(out / "series_meta.csv").set_index("key").ko
    buy, sell = [], []
    for grp, keys in GROUP.items():
        for key in keys:
            g7, g30 = p[(p.key == key) & (p.target == "d7")], p[(p.key == key) & (p.target == "d30")]
            if len(g7) > 200:
                buy.append({"key": key, "ko": meta[key], "group": grp, "week_cost_pct": WEEK_COST[grp] * 100} | buyer(g7, WEEK_COST[grp]))
            if grp == "store" and len(g30) > 200:
                sell.append({"key": key, "ko": meta[key], "month_cost_pct": MONTH_COST[grp] * 100} | seller(g30, MONTH_COST[grp]))
    return pd.DataFrame(buy), pd.DataFrame(sell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    b, s = run(a.out)
    b.round(3).to_csv(a.out / "econ_buy.csv", index=False)
    s.round(3).to_csv(a.out / "econ_sell.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(b.round(2).to_string())
    print(s.round(2).to_string())
