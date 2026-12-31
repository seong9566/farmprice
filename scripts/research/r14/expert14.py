"""품목마다 모든 전문가의 다음 달 오차를 같은 달끼리 견준 표(기존 유망 후보 재검증, 부9). python expert14.py → expert14.csv

전문가마다 값이 있는 달이 다르므로, 그 달들만 골라 12차·13차·'지금 값 그대로'도 함께 다시 잰다. 채점 뒤에 만든 참고 표이며 고르기에 쓰지 않았다.
"""
import pandas as pd
from common14 import C, KO, OUT, SIX, ape, holm, judge
from dash14 import EX

if __name__ == "__main__":
    d = pd.read_parquet(OUT / "final14_NM.parquet")
    d = d[d.goal.astype(str).between(*C) & d.actual.notna()]
    rows = []
    for i in SIX:
        g = d[d["item"].astype(str) == i]
        for c, n in {**EX, "S": "13차 계속 배우는 결합", "T14": "14차 해외 경험", "F14": "14차 실패 예상 결합"}.items():
            v = g.dropna(subset=[c, "r12"]) if c in g else g[:0]
            if len(v) < 24:
                continue
            j = judge(v[c], v.r12, v.actual, v.goal.astype(str))
            rows.append({"품목": KO[i], "전문가": n, "달": len(v), "오차": ape(v[c], v.actual).mean(), "같은 달 12차": ape(v.r12, v.actual).mean(), "같은 달 13차": ape(v.r13, v.actual).mean(), "12차보다 준 몫(%)": j["gain_pct"], "p": j["p"]})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t.sort_values(["품목", "오차"]).to_csv(OUT / "expert14.csv", index=False)
    print(t.sort_values(["품목", "오차"]).groupby("품목").head(5).round(2).to_string())
    print(t[t.전문가.str.contains("경매|9차 전역")].round(2).to_string())
