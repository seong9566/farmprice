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


def limits(out: Path, t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    s, rows = t["scores"], []
    s = s[(s.period == "head")]
    pick = lambda item, name, view, sample, method: s[(s["item"] == item) & (s.target == name) & (s["view"] == view) & (s["sample"] == sample) & (s.method == method)].mape  # noqa: E731
    for item, goals in S.TARGET.items():
        for name, goal in goals.items():
            if name == "ANN":
                a = t["annual"]
                a = a[(a["item"] == item) & (a.period == "2017-2026")].set_index("method").mape
                naive, mine, view = a["last"], a["oper"], "12월 초"
            elif name in ("D7", "D30"):
                naive, mine, view = pick(item, name, "all", "each", "now").iloc[0], pick(item, name, "all", "each", "r7_stack").iloc[0], "all"
            else:
                view = "d23" if name == "NM" and item != "bulb" else "all"
                mine = pick(item, name, view, "served", "r7_served").iloc[0]
                last = pick(item, name, view, "served", "ma7")  # 최근 7일 평균을 그대로 둔 값
                naive = last.iloc[0] if len(last) else np.nan
                if item == "bulb":
                    naive = np.nan
            rows.append({"item": item, "target": name, "view": view, "goal": goal, "naive": naive, "r7": mine, "need_r2_pct": need(goal, naive) * 100 if naive == naive else np.nan,
                         "got_r2_pct": need(mine, naive) * 100 if naive == naive else np.nan, "met": mine <= goal})
    return pd.DataFrame(rows)


def bulb_naive(out: Path) -> dict:
    """통마늘: 지난달 값을 그대로 둔 오차(대표 기간)."""
    m = pd.read_parquet(out / "mon7_pred.parquet")
    m = m[(m["item"] == "bulb") & m.actual.notna() & (m.goal >= "2022-01") & (m.goal <= X.HEAD_TO)]
    return {S.MON_NAME[k]: float(X.ape(g.month_last, g.actual).mean()) for k, g in m.groupby("k")}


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
    t = {k: pd.read_csv(args.out / f"{k}.csv") for k in ("scores", "annual")}
    lim = limits(args.out, t)
    naive = bulb_naive(args.out)
    at = (lim["item"] == "bulb") & lim.target.isin(naive)
    lim.loc[at, "naive"] = lim.target[at].map(naive)
    lim.loc[at, "need_r2_pct"], lim.loc[at, "got_r2_pct"] = need(lim.goal[at], lim.naive[at]) * 100, need(lim.r7[at], lim.naive[at]) * 100
    lim.round(3).to_csv(args.out / "limits.csv", index=False)
    sp = spikes(args.out, args.data_dir)
    sp.round(3).to_csv(args.out / "spikes.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(lim.round(2).to_string())
    print(sp[sp.kind != "평소"].round(2).to_string())


if __name__ == "__main__":
    main()
