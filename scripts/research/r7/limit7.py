"""H6과 급등락: 목표에 닿으려면 가격 변화를 얼마나 미리 알아야 하는지, 크게 움직인 때의 오차는 어떤지.

    python scripts/research/r7/limit7.py --out out/r7 --data-dir data     # limits.csv, spikes.csv, limit_day.csv

필요 설명력 = 1 − (목표 ÷ 현재 가격을 그대로 둔 오차)². 오차가 변화의 크기에 비례한다고 보고, 변화의 분산 가운데 몇 %를 미리 알아야 목표에 닿는지를 어림한 값이다.
얻은 설명력은 같은 식에 7차의 오차를 넣은 값이다. 채택 판정이 아니라 한계를 가늠하는 진단이다.
급등락은 기준일의 현재 가격에서 정답까지의 움직임이 문턱(양파·사과·배 10%, 나머지 5%)을 넘은 줄이다. 무엇이 급등락인지는 정답을 본 뒤에야 알 수 있으므로 예측에 쓸 수 없는 나눔이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X
import score7 as S
from unc7 import SPIKE


def need(goal: float, naive: float) -> float:
    return 1 - (goal / naive) ** 2


def limits(out: Path, t: dict[str, pd.DataFrame], data_dir: Path | None) -> pd.DataFrame:
    """현재 가격을 그대로 둔 값과 7차를 같은 줄에서 견준다. 월 대상의 '현재 가격'은 최근 7일 평균이고, 그 값이 없는 줄(품종이 바뀌는 달 등)은 뺀다."""
    d, m, rows = S.load_day(out), S.load_mon(out, data_dir), []
    d, m = d[d.period == "head"], m[m.period == "head"]
    for item, goals in S.TARGET.items():
        for name, goal in goals.items():
            if name == "ANN":
                a = t["annual"]
                a = a[(a["item"] == item) & (a.period == "2017-2026")].set_index("method").mape
                naive, mine, view, n = a["last"], a["oper"], "12월 초", 10
            elif name in ("D7", "D30"):
                q = d[(d["item"] == item) & (d.target == name.lower())].dropna(subset=["r7_stack"])
                naive, mine, view, n = S.mape(q, "now"), S.mape(q, "r7_stack"), "all", q.block.nunique()
            else:
                k = {v: k for k, v in S.MON_NAME.items()}[name]
                q = m[(m["item"] == item) & (m.k == k)]
                view = "d23" if name == "NM" and item != "bulb" else "all"
                q = q[q.on == 23] if view == "d23" else q
                q = q.assign(flat=q.month_last) if item == "bulb" else q.assign(flat=q.ma7).dropna(subset=["flat"])
                naive, mine, n = S.mape(q, "flat"), S.mape(q, "r7_served"), q.block.nunique()
            rows.append({"item": item, "target": name, "view": view, "blocks": n, "goal": goal, "naive": naive, "r7": mine, "need_r2_pct": need(goal, naive) * 100, "got_r2_pct": need(mine, naive) * 100, "met_on_these_rows": mine <= goal})
    return pd.DataFrame(rows)


def spikes(out: Path, data_dir: Path | None) -> pd.DataFrame:
    d, m, rows = S.load_day(out), S.load_mon(out, data_dir), []
    d = d[d.period == "head"].assign(ref=lambda t: t.now, name=lambda t: t.target.map(S.DAY_NAME), mine=lambda t: t.r7_stack, base=lambda t: t.now)
    m = m[(m.period == "head") & (m["item"] != "bulb")].assign(ref=lambda t: t["last"].fillna(t.base_now), name=lambda t: t.k.map(S.MON_NAME), mine=lambda t: t.r7_served)
    for t, prior in ((d, S.DAY_PRIOR + ["ma7", "season_half"]), (m, S.MON_PRIOR + ["S_last", "mtd_05"])):
        for (item, name), g in t.groupby(["item", "name"], sort=False):
            g = g.dropna(subset=["mine", "base", "actual", "ref"])
            move = np.exp(g.actual - g.ref) - 1
            cut = SPIKE.get(item, 0.05)
            for label, q in (("급등", g[move >= cut]), ("급락", g[move <= -cut]), ("평소", g[move.abs() < cut]), ("전체", g)):
                if q.block.nunique() < 3:
                    continue
                r = {"item": item, "target": name, "kind": label, "threshold_pct": cut * 100, "n": len(q), "blocks": q.block.nunique(), "share_pct": len(q) / len(g) * 100,
                     "base": S.mape(q, "base"), "r7": S.mape(q, "mine"), "r7_bias_pct": float((np.exp(q.mine - q.actual) - 1).mean() * 100)}
                scores = {c: S.mape(q.dropna(subset=[c]), c) for c in prior if c in q and q[c].notna().mean() > 0.5}
                if scores:
                    best = min(scores, key=scores.get)
                    r |= {"best_other": best, "best_other_mape": scores[best]}
                lo, hi = S.block_ci(q.block.to_numpy(), X.ape(q.mine, q.actual) - X.ape(q.base, q.actual))
                rows.append(r | {"gain_vs_base_pct": (1 - r["r7"] / r["base"]) * 100, "diff_low": lo, "diff_high": hi})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    t = {"annual": pd.read_csv(args.out / "annual.csv")}
    lim = limits(args.out, t, args.data_dir)
    lim.round(3).to_csv(args.out / "limits.csv", index=False)
    sp = spikes(args.out, args.data_dir)
    sp.round(3).to_csv(args.out / "spikes.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(lim.round(2).to_string())


if __name__ == "__main__":
    main()
