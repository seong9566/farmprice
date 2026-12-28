"""칸마다의 최종 선정과 1~6차 최고 대비 개선율.

    python scripts/research/r7/final7.py --out out/r7 --data-dir data      # final.csv

선정 규칙(계획서 5절 H1의 실패 조건): 대표 기간 공통 표본의 판정이 CONFIRMED·BETTER_NOT_SIG이면 7차 결합, TIE·WORSE이면 그 칸의 기존 최고 후보(더 단순하거나 이미 있던 쪽).
'기존 최고'는 1~6차 후보와 단순 기준 가운데 대표 기간 점수가 가장 좋은 것이라, 점수를 본 뒤에 고른 값이다. 그래서 '최종 선정'의 대표 기간 점수는 낙관적이고, 다른 기간(2017~2021) 값을 함께 적는다.
서비스 표본에서는 고른 방법의 값이 없는 줄을 7차 서비스 값(→ 운영)으로 채운다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import score7 as S

LABEL = {"r7_stack": "7차 통합 결합", "r4_stack": "4차 결합", "r2_ridge_heads": "2차 단기 릿지(마릿수 포함)", "r6_stacking": "6차 Stacking", "r6_fixed_share": "6차 Fixed Share", "r6_adapt_smooth": "6차 적응형",
         "season_half": "최근 가격 + 평년 계절 움직임의 절반", "S_last": "운영 + 마지막 가격 절반 보정", "mtd_05": "운영 + 당월 평균 절반 보정", "ma7": "최근 7일 평균", "ma30": "최근 30일 평균", "now": "현재 가격", "base": "운영 예측"}
PRIOR = set(S.DAY_PRIOR + S.MON_PRIOR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    d, m, v = S.load_day(args.out), S.load_mon(args.out, args.data_dir), pd.read_csv(args.out / "verdicts.csv")
    v = v[v["view"] == "all"].set_index(["item", "target"])
    rows = []
    cells = [(i, n, "all", d[(d["item"] == i) & (d.target == n.lower())], "now", "r7_stack") for i in d["item"].unique() for n in ("D7", "D30")]
    for i in m["item"].unique():
        for k, n in S.MON_NAME.items():
            g = m[(m["item"] == i) & (m.k == k)]
            for view, q in (("all", g), ("d23", g[g.on == 23]), ("eom", g[g.eom])):
                if view == "all" or (i != "bulb" and n in ("NM", "M3", "M6")):
                    cells.append((i, n, view, q, "base", "r7_served"))
    for item, name, view, q, base, mine in cells:
        goal = S.TARGET[item].get(name)
        r = {"item": item, "target": name, "view": view, "goal": goal}
        if (item, name) in v.index:
            j = v.loc[(item, name)]
            rival, decision = j.best_rival, j.decision
            choice = "r7_stack" if decision in ("CONFIRMED", "BETTER_NOT_SIG") else rival
        else:
            rival, decision, choice = None, "새 후보 없음", "base"
        ok = q.comparable.astype(bool) if "comparable" in q else pd.Series(True, q.index)  # 품종이 바뀌는 달의 후보 값은 다른 품종의 가격이라 쓰지 않는다
        q = q.assign(final=q[choice].where(ok).fillna(q[mine]) if choice in q else q[mine])
        if rival in q:
            q = q.assign(prior=q[rival].where(ok).fillna(q[base]))
        for period in ("head", "other"):
            u = q[(q.period == period)].dropna(subset=[mine])
            if u.block.nunique() < 6:
                continue
            tag = "" if period == "head" else "other_"
            r |= {tag + "blocks": u.block.nunique(), tag + "oper": S.mape(u, base), tag + "r7": S.mape(u, mine), tag + "final": S.mape(u, "final")}
            if rival in q:
                r[tag + "prior"] = S.mape(u, "prior")
                if period == "head":
                    lo, hi = S.block_ci(u.block.to_numpy(), S.X.ape(u["final"], u.actual) - S.X.ape(u["prior"], u.actual))
                    r |= {"final_vs_prior_low": lo, "final_vs_prior_high": hi}
        if "final" not in r:
            continue
        r |= {"best_before_r7": LABEL.get(rival, rival), "from_earlier_round": rival in PRIOR, "decision": decision, "final_method": LABEL.get(choice, choice),
              "gain_vs_oper_pct": (1 - r["final"] / r["oper"]) * 100, "gain_vs_prior_pct": (1 - r["final"] / r["prior"]) * 100 if "prior" in r else np.nan,
              "met": bool(goal is not None and r["final"] <= goal), "gap_pp": r["final"] - goal if goal else np.nan}
        rows.append(r)
    t = pd.DataFrame(rows)
    t.round(3).to_csv(args.out / "final.csv", index=False)
    pd.set_option("display.width", 280, "display.max_rows", 300, "display.max_columns", 30)
    show = t[t.goal.notna() & ((t["view"] == "all") | ((t.target == "NM")))]
    print(show[["item", "target", "view", "goal", "blocks", "oper", "prior", "r7", "final", "final_method", "decision", "gain_vs_oper_pct", "gain_vs_prior_pct", "met", "other_oper", "other_prior", "other_r7", "other_final"]].round(2).to_string())


if __name__ == "__main__":
    main()
