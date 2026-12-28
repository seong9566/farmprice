"""9차 경제적 가치 모의. **가상 계산이며 실거래가 아니다.** 도매가(농산물)·경락가(축산)에 그대로 사고판다고 가정한다.

    python scripts/research/r9/econ9.py --work out/r9 --r8 out/r8 --period head    # econ9.csv

사용자마다 결정, 예측 기간, 비용이 다르다. 모든 규칙은 기준일까지의 정보만 쓴다. 비교 상대는 예측을 쓰지 않는 규칙 가운데 정답을 본 뒤 가장 나았던 것이다(예측에 불리함).
  구매(정육점·음식점·소매점): 매주 같은 양이 필요하다. 오를 것 같으면 두 주 치를 산다(다음 주는 재고로 버팀).
  유통업체: 저장 품목을 30일 치 미리 살지(지금/절반/나중) 정한다.
  농가: 저장 품목을 지금 팔지, 절반만 팔지, 30일 미룰지. 축산 농가: 출하를 7일 미룰지.
비용(보관, 감모, 품질 저하, 품절 위험, 거래·물류)은 근거가 약한 가정이라 낮음·보통·높음 셋으로 따로 돌린다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from econ8 import GROUP, buyer
from score7 import block_ci
from score9 import PERIOD

WEEK = {"store": 0.006, "semi": 0.03, "fresh": 0.10, "meat": 0.01}  # 한 주 더 둘 때: 보관·감모·품질·한 번 더 나르는 값
MONTH = 0.025
FEED = 0.012  # 가축을 한 주 더 먹이는 값(늘어난 무게를 뺀 순비용)
SCALE = {"낮음": 0.5, "보통": 1.0, "높음": 2.0}
USERS = {"정육점": ("meat",), "음식점": ("semi", "fresh"), "소매점": ("semi", "store")}


def hold(g: pd.DataFrame, cost: float, side: int) -> dict:
    """side=+1 파는 쪽(미루면 y만큼 더 받음), -1 사는 쪽(지금 사 두면 y만큼 아낌. 비용을 뺀 이득이 같은 꼴이다)."""
    g = g.dropna(subset=["y", "r9"]).sort_values("date")
    gain = np.expm1(g.y.to_numpy()) - cost
    f = np.expm1(g.r9.to_numpy()) - cost
    rules = {"forecast": (f > 0).astype(float), "split": np.where(f > cost, 1.0, np.where(f > -cost, 0.5, 0.0)), "season": (np.expm1(g.season_full.to_numpy()) > cost).astype(float), "always": np.ones(len(g)),
             "now": np.zeros(len(g)), "half": np.full(len(g), 0.5), "oracle": (gain > 0).astype(float)}
    r = {k: v * gain * 100 for k, v in rules.items()}
    plain = ("season", "always", "now", "half")
    best = max(plain, key=lambda k: r[k].mean())
    block = g.date.dt.to_period("M").astype(str).to_numpy()
    out = {"n": len(g), "best_plain": best, "plain_pct": r[best].mean(), "forecast_pct": r["forecast"].mean(), "split_pct": r["split"].mean(), "oracle_pct": r["oracle"].mean(), "acted_pct": rules["forecast"].mean() * 100}
    for k in ("forecast", "split"):
        lo, hi = block_ci(block, r[k] - r[best])
        out |= {f"{k}_extra_pp": (r[k] - r[best]).mean(), f"{k}_ci_low": lo, f"{k}_ci_high": hi}
    out["worst_month_pct"] = pd.Series(r["forecast"]).groupby(block).mean().min()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    a = ap.parse_args()
    p = pd.read_parquet(a.work / "pred9.parquet") if a.period == "head" else None
    lo, hi = PERIOD[a.period]
    p = p[(p.date >= lo) & (p.date <= pd.Period(hi, "M").end_time)]
    ko = pd.read_csv(a.r8 / "series_meta.csv").set_index("key").ko
    rows = []
    for level, mult in SCALE.items():
        for user, groups in USERS.items():
            for grp in groups:
                for key in GROUP[grp]:
                    g = p[(p.key == key) & (p.target == "d7")]
                    if len(g) < 200:
                        continue
                    b = buyer(g.assign(now_abs=g.now, g8=g.r9), WEEK[grp] * mult)
                    rows.append({"user": user, "decision": "한 주 치를 살지 두 주 치를 살지", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": WEEK[grp] * mult * 100, "n": b["weeks"], "best_plain": b["best_no_forecast"],
                                 "plain_pct": b[f"save_{b['best_no_forecast']}_pct"], "forecast_pct": b["save_forecast_pct"], "oracle_pct": b["save_oracle_pct"], "acted_pct": b["use_forecast_pct"],
                                 "forecast_extra_pp": b["extra_vs_best_pp"], "forecast_ci_low": b["extra_ci_low"], "forecast_ci_high": b["extra_ci_high"]})
        for key in GROUP["store"]:
            g = p[(p.key == key) & (p.target == "d30")]
            if len(g) >= 200:
                rows.append({"user": "유통업체", "decision": "30일 치를 지금 살지 나중에 살지", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": MONTH * mult * 100, **hold(g, MONTH * mult, -1)})
                rows.append({"user": "농가", "decision": "지금 팔지 30일 미룰지", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": MONTH * mult * 100, **hold(g, MONTH * mult, 1)})
        for key in GROUP["meat"]:
            g = p[(p.key == key) & (p.target == "d7")]
            rows.append({"user": "축산 농가", "decision": "출하를 7일 미룰지", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": FEED * mult * 100, **hold(g, FEED * mult, 1)})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(a.work / "econ9.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    print(t[t.cost_level == "보통"][["user", "ko", "n", "best_plain", "plain_pct", "forecast_pct", "split_pct", "oracle_pct", "forecast_extra_pp", "forecast_ci_low", "forecast_ci_high"]].round(2).to_string())
