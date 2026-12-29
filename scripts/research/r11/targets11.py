"""지시문 17절의 목표와 결과를 한 표에. R11의 공식 가격은 R10과 같으므로(가설 H1·H2 탈락) 같은 값을 '9시에 알 수 있는 자료만' 쓰는 기준으로 다시 잰다.

    python scripts/research/r11/targets11.py      # targets11.csv, day22.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r7")]
import data11 as D

R10 = Path("/mnt/project-files/data/processed/research-r10/results")
KO = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
NM = {"onion": (6.0, 5.0), "bulb": (3.5, 3.0), "clove": (1.7, 1.3), "apple": (6.5, 5.5), "pear": (6.5, 5.5), "beef": (2.3, 2.0), "pork": (3.5, 3.0)}
YEAR = {"onion": 18, "bulb": 8.5, "clove": 7, "apple": 13, "pear": 11, "beef": 5.5, "pork": 6}
CUT = {("5부위", "23일 9시"): 2.3, ("5부위", "말일"): 1.9, ("삼겹살", "말일"): 2.3, ("목심", "말일"): 2.3, ("앞다리", "말일"): 1.9, ("뒷다리", "말일"): 1.5, ("등심", "말일"): 1.3}
ape = lambda p, y: float((np.abs(np.expm1(p - y)) * 100).mean())


def late_bulb() -> float:
    e = pd.read_parquet(D.W / "r11/ann_head_pred.parquet")
    e = e[(e["item"] == "bulb") & (e.year >= 2022)]
    return ape(e.oper, e.actual)


def main() -> None:
    t = pd.read_parquet(R10 / "old10_pred.parquet")
    ch = pd.read_csv(HERE.parent / "r10/choice10.csv")
    ch = ch[ch.space == "old"].set_index(["key", "target"]).final
    old = pd.read_csv(R10 / "head10_old.csv")
    ops = old[old.view == "all"].set_index(["item", "target"])
    rows, d22 = [], []

    def add(kind, item, what, base, r10, r11, goal, stretch=None, n=None, note=""):
        rows.append({"kind": kind, "item": item, "what": what, "r10": base, "r11": r11, "r10_same_rows": r10, "target": goal, "stretch": stretch, "met": bool(r11 <= goal) if kind != "높을수록" else bool(r11 >= goal), "n": n, "note": note})

    for k, ko in KO.items():
        g = t[(t["item"] == k) & (t.k == 1) & t.actual.notna()]
        g = g[(g.goal.astype(str) >= "2022-01") & (g.goal.astype(str) <= "2026-11")]
        if k == "beef":  # 10차와 같은 줄: 9차까지의 비교 구간(2023년부터)
            g = g[g.period == "head"]
        f = ch.get((k, "NM"), "o10")
        v = {}
        for on in (22, 23):
            q = g[g.on == on].dropna(subset=[f])
            v[on] = ape(q[f], q.actual) if len(q) else np.nan
            d22.append({"item": ko, "on": on, "n": len(q), "months": q.goal.nunique(), "final": f, "mape": v[on], "ops": ape(q.base, q.actual) if len(q) else np.nan})
        if k == "bulb":  # 운영 예측은 달마다 한 번만 새로 내므로 22일에 알던 값과 23일에 알던 값이 같다(10차 보고서의 값)
            add("다음 달", ko, "23일 오전 9시(22일까지의 값)", 4.28, 4.28, 4.28, *NM[k], note="10차 보고서의 값. 월 1회 갱신이라 9시 기준에서도 같음")
            add("연간", ko, "전년 11월에 낸 다음 해", 9.37, 9.37, 9.37, YEAR[k], note=f"10차 보고서의 값. 2022년부터만 보면 {late_bulb():.2f}")
            continue
        add("다음 달", ko, "23일 오전 9시(22일까지의 값)", v[23], v[22], v[22], *NM[k], n=int((g.on == 22).sum()), note="10차의 23일 값은 그날 장이 끝난 뒤 자료를 썼음")
        for tg, cut, nm in (("D7", 0.9, "7일 뒤"), ("D30", 0.85, "30일 뒤"), ("M3", 0.9, "3개월"), ("M6", 0.9, "6개월")):
            if (k, tg) in ops.index:
                o = ops.loc[(k, tg)]
                add("기간별", ko, nm, o.final_mape, o.final_mape, o.final_mape, o.final_mape * cut, n=int(o.n), note="R10보다 줄여야 하는 목표. R11 가격 = R10")
    e = pd.read_parquet(D.W / "r11/ann_head_pred.parquet")
    a = pd.DataFrame({"oper": np.abs(np.expm1(e.oper - e.actual)) * 100, "item": e["item"], "year": e.year})
    late = a[a.year >= 2022].groupby("item").oper.mean()
    a = a.groupby("item").agg(oper=("oper", "mean"), years=("year", "nunique"))
    for k, g in YEAR.items():
        if k == "bulb":
            continue
        add("연간", KO[k], "전년 11월에 낸 다음 해", a.oper[k], a.oper[k], a.oper[k], g, note=f"{a.years[k]}개 해(지시문의 현재 값과 같은 기준). 2022년부터만 보면 {late[k]:.2f}")
    h = pd.read_csv(D.W / "r11/head_hypo.csv")
    h = h[(h.cand == "cut11") & (h.against == "c10") & h.target.str.contains("2024-01~")]
    for (p, w), g in CUT.items():
        r = h[(h["item"] == p) & h.target.str.contains(w)].iloc[0]
        add("돼지 부위", p, "다음 달 " + w, r.mape_ref, r.mape_ref, r.mape_ref, g, n=int(r.n), note=f"2024-01~2026-11, 35개월. 채택하지 않은 11차 후보 cut11은 {r.mape_cand:.2f}")
    s = pd.read_csv(R10 / "head10_spike.csv")
    for k, ko in KO.items():
        x = s[(s.key == k) & (s.target == "D30") & (s.side == "up")]
        if len(x):
            x = x.iloc[0]
            for c, g, nm in (("auc", 0.85, "30일 급등 AUC"), ("recall_pct", 50, "30일 급등 재현율"), ("precision_pct", 65, "30일 급등 정밀도")):
                add("높을수록", ko, nm, x[c], x[c], x[c], g, note="R11 = R10. 행동 상태를 더한 시험은 spike_head.csv")
        o = ops.loc[(k, "NM")] if (k, "NM") in ops.index else None
        if o is not None:
            for tg, nm in (("D7", "7일 뒤"), ("D30", "30일 뒤")):
                if (k, tg) in ops.index:
                    w = ops.loc[(k, tg)].direction_hit
                    add("높을수록", ko, nm + " 방향 적중률", w, w, w, 65)
            add("기간별", ko, "다음 달 가장 큰 오차 10%", o.top10, o.top10, o.top10, o.top10 * 0.8)
    r = pd.DataFrame(rows)
    r.to_csv(D.W / "r11/targets11.csv", index=False)
    pd.DataFrame(d22).to_csv(D.W / "r11/day22.csv", index=False)
    print(r.drop(columns=["note", "r10_same_rows"]).round(2).to_string())
    print(pd.DataFrame(d22).round(2).to_string())


if __name__ == "__main__":
    main()
