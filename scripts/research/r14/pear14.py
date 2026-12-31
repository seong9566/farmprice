"""배 개선의 원인(부5, R13 추가 검토 A). 요소를 하나씩 빼고, 기간을 바꿔 견주고, 같은 방식을 다른 품목에 옮긴다.

    python pear14.py      # pear14_cut.csv(기간), pear14_drop.csv(요소), pear14_month.csv, pear14_weight.csv, pear14_move.csv
"""

import numpy as np
import pandas as pd
from common14 import A, C, KO, OUT, SIX, W, ape, boot, judge

import experts13 as E
import final13 as F

GROUPS = {"1~7차 옛 모델": lambda c: c.startswith("o_"), "해마다 다시 배운 13차 모델": lambda c: c in ("ridge13", "tree13"), "9·10차 모델": lambda c: c in ("r9", "A", "c10", "g10", "o10"), "11·12차 모델": lambda c: c in ("path12", "C11", "F11"), "8차와 지난달 값": lambda c: c in ("g8", "last")}


def months_out(goal: pd.Series, k: str) -> pd.Series:
    m = goal.str[5:]
    return {"전체": goal == goal, "2022-09, 2024-09 제외": ~goal.isin(["2022-09", "2024-09"]), "9월 모두 제외": m != "09", "8~9월 모두 제외": ~m.isin(["08", "09"]), "최근 1년": goal >= "2025-12", "최근 2년": goal >= "2024-12", **{f"{y}년만": goal.str[:4] == y for y in map(str, range(2022, 2027))}, **{f"{y}년 제외": goal.str[:4] != y for y in map(str, range(2022, 2027))}, "추석 달(9월, 2025년 10월)만": goal.isin(["2022-09", "2023-09", "2024-09", "2025-10", "2026-09"])}[k]


CUTS = ["전체", "2022-09, 2024-09 제외", "9월 모두 제외", "8~9월 모두 제외", *(f"{y}년만" for y in range(2022, 2027)), "최근 1년", "최근 2년", *(f"{y}년 제외" for y in range(2022, 2027)), "추석 달(9월, 2025년 10월)만"]


def main() -> None:
    d = pd.read_parquet(W / "r13/final_NM.parquet")
    d["date"], d["known"] = pd.to_datetime(d.date), pd.to_datetime(d.known)
    p = d[d["item"] == "pear"].sort_values("date").reset_index(drop=True)
    v = p.goal.between(*C) & p.actual.notna()
    rows = []
    for k in CUTS:
        q = p[v & months_out(p.goal, k)]
        r = {"조건": k, "달": len(q), **{n: ape(q[c], q.actual).mean() for n, c in (("9차", "r9"), ("12차", "r12"), ("13차", "r13"))}}
        lo, hi, pv = boot(q.goal, ape(q.r13, q.actual) - ape(q.r12, q.actual)) if len(q) > 6 else (np.nan,) * 3
        rows.append({**r, "13차가 준 몫(%)": (1 - r["13차"] / r["12차"]) * 100, "차이 낮음": lo, "차이 높음": hi, "p": pv, "이긴 달": int((ape(q.r13, q.actual) < ape(q.r12, q.actual)).sum())})
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "pear14_cut.csv", index=False)
    print(c.round(2).to_string())
    # 달마다의 오차
    q = p[v].assign(e9=ape(p.r9[v], p.actual[v]), e12=ape(p.r12[v], p.actual[v]), e13=ape(p.r13[v], p.actual[v]))
    q[["goal", "now", "actual", "r9", "r12", "r13", "e9", "e12", "e13"]].to_csv(OUT / "pear14_month.csv", index=False)
    # 요소 제거와 다른 품목으로 옮기기
    out, wt = [], []
    for item in SIX:
        g = d[d["item"] == item].sort_values("date").reset_index(drop=True)
        cols = E.cols_of(g, False, ("2016-01", "2018-12"))
        s, w = F.stack(g, cols, False, True)
        full = F.feed(g, s, False)
        var = {"그대로(13차 방식)": full, "되먹임 뺌": s, "계속 배우기 뺌(가운데 값)": g[cols].median(axis=1).to_numpy(), "가운데 값에 되먹임만": F.feed(g, g[cols].median(axis=1).to_numpy(), False)}
        for n, f in GROUPS.items():
            left = [x for x in cols if not f(x)]
            if len(left) < len(cols):
                var[f"{n} 뺌"] = F.feed(g, F.stack(g, left, False), False)
        for x1 in ("o_seas_now", "c10", "r9"):
            if x1 in cols:
                left = [x for x in cols if x != x1]
                var[f"하나만 뺌: {x1}"] = F.feed(g, F.stack(g, left, False), False)
        one = [x for x in cols if GROUPS["1~7차 옛 모델"](x)]
        var["옛 모델만"] = F.feed(g, F.stack(g, one, False), False)
        # 몫을 2021년 말에서 멈춤: 그 뒤로는 배우지 않음
        i0 = int((g.date < "2022-01-01").sum()) - 1
        med = g[cols].median(axis=1)
        Q = g[cols].apply(lambda c: c.fillna(med)).sub(med, axis=0).fillna(0).to_numpy()
        var["2021년에서 몫 고정"] = np.where(np.arange(len(g)) > i0, med + Q @ np.nan_to_num(w[i0]), s)
        for per, nm in ((A, "2016~2021"), (C, "2022~2026-11")):
            k = g.goal.between(*per) & g.actual.notna() & g.r12.notna()
            for n, x in var.items():
                x = pd.Series(x, g.index)[k].fillna(g.r12[k])
                j = judge(x, g.r12[k], g.actual[k], g.goal[k])
                z = ~g.goal[k].isin(["2022-09", "2024-09"])
                out.append({"item": item, "기간": nm, "요소": n, "MAPE": j["cand"], "12차": j["ref"], "준 몫(%)": j["gain_pct"], "p": j["p"], "두 달 뺀 MAPE": ape(x[z], g.actual[k][z]).mean()})
        if item == "pear":
            k = g.goal.isin(["2022-08", "2022-09", "2023-09", "2024-08", "2024-09", "2025-09", "2025-10", "2026-09"])
            z = pd.DataFrame(w, columns=cols)[k].assign(goal=g.goal[k])
            wt = z.melt("goal", var_name="모델", value_name="몫")
            wt["벗어남(%)"] = [np.expm1(g[m][g.goal == t].iloc[0] - med[g.goal == t].iloc[0]) * 100 for t, m in zip(wt.goal, wt.모델)]
            wt["정답까지(%)"] = [np.expm1(g.actual[g.goal == t].iloc[0] - med[g.goal == t].iloc[0]) * 100 for t in wt.goal]
            wt["당김(%)"] = wt.몫 * wt["벗어남(%)"]
            wt.to_csv(OUT / "pear14_weight.csv", index=False)
    o = pd.DataFrame(out)
    o.to_csv(OUT / "pear14_drop.csv", index=False)
    print(o[o.기간 == "2022~2026-11"].pivot(index="요소", columns="item", values="MAPE")[list(SIX)].round(2).to_string())
    print(o[o.기간 == "2016~2021"].pivot(index="요소", columns="item", values="MAPE")[list(SIX)].round(2).to_string())
    x = wt[wt.goal.isin(["2022-09", "2024-09"])].sort_values(["goal", "당김(%)"])
    print(x.groupby("goal").head(5).round(2).to_string(), "\n", x.groupby("goal").tail(3).round(2).to_string())


if __name__ == "__main__":
    main()
