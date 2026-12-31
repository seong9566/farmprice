"""추가 목표(지시문 17절) 점검: 급등락 구간 오차, 최악 10%, 방향, 회복 시점. -> extra14.csv, recover14.csv"""

import numpy as np
import pandas as pd
from common14 import C, OUT, SIX, ape, boot, month_of


def seg() -> None:
    rows = []
    for t in ("NM", "M3", "D7", "D14", "D30", "A30"):
        d = pd.read_parquet(OUT / f"final14_{t}.parquet")
        d = d[d.goal.between(*C) & d.actual.notna() & d.r12.notna() & d.r14.notna() & d.now.notna()].reset_index(drop=True)
        mv = np.expm1(d.actual - d.now).abs() * 100
        for nm, k in {"모두": mv >= 0, "10% 넘게 움직인 때": mv >= 10, "20% 넘게 움직인 때": mv >= 20, "5% 안에서 움직인 때": mv < 5}.items():
            g = d[k]
            if len(g) < 10:
                continue
            e = {c: ape(g[c], g.actual) for c in ("r12", "r13", "r14", "now")}
            top = lambda x: np.sort(x)[-max(1, len(x) // 10):].mean()
            lo, hi, p = boot(g.goal, e["r14"] - e["r12"], 4000)
            sg = lambda c: (np.sign(g[c] - g.now) == np.sign(g.actual - g.now))[g[c] != g.now].mean() * 100
            six = g.groupby("item").apply(lambda q: (np.sign(q.r14 - q.now) == np.sign(q.actual - q.now))[q.r14 != q.now].mean() * 100)
            rows.append({"목표": t, "구간": nm, "n": len(g), "달": g.goal.nunique(), **{f"오차 {c}": x.mean() for c, x in e.items()}, "14차가 12차보다 준 몫(%)": (1 - e["r14"].mean() / e["r12"].mean()) * 100, "p": p, "최악 10% 12차": top(e["r12"]), "최악 10% 14차": top(e["r14"]), "최악 10% 준 몫(%)": (1 - top(e["r14"]) / top(e["r12"])) * 100, "방향 12차": sg("r12"), "방향 13차": sg("r13"), "방향 14차": sg("r14"), **{f"방향 {i}": six.get(i) for i in SIX}})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "extra14.csv", index=False)
    print(r.round(1).to_string())


def recover() -> None:
    """지난 한 달에 15% 넘게 움직인 뒤, 그 움직임의 절반을 되돌리는 데 몇 달이 걸리나. 장기 모델의 길과 평년 계절로 맞혀 본다."""
    f = pd.read_parquet(OUT / "table14.parquet", columns=["country", "item", "t", "c4"])
    f = f[f.country == "KR"]
    L = pd.concat([pd.read_parquet(OUT / f"long_{h}.parquet") for h in range(1, 7)]).merge(f, on=["country", "item", "t"])
    L = L[(L.c4.abs() >= np.log(1.15)) & ~L["item"].isin(["apple", "pear"])]
    L["goal0"] = month_of(L.t).astype(str)
    rows = []
    for (i, t), g in L.groupby(["item", "t"]):
        g = g.sort_values("h")
        if len(g) < 6 or g.y.isna().any():
            continue
        k = -np.sign(g.c4.iloc[0]) * 0.5 * abs(g.c4.iloc[0])
        first = lambda v: next((h for h, x in zip(g.h, v) if (x <= k if k < 0 else x >= k)), 7)
        rows.append({"item": i, "t": t, "때": g.goal0.iloc[0], "방향": "오른 뒤" if k < 0 else "내린 뒤", "실제": first(g.y), "해외 함께": first(g["tree|함께"]), "한국만": first(g["tree|한국만"]), "평년 계절": first(g["계절"].fillna(0))})
    d = pd.DataFrame(rows)
    d["해"] = d["때"].str[:4].astype(int)
    v, a = d[d.때.between(*C)], d[(d.해 < 2022)]
    out = []
    for nm, g in {"모두": v, **dict(list(v.groupby("방향")))}.items():
        med = int(a[a.방향 == nm].실제.median()) if nm != "모두" else int(a.실제.median())
        q = g.assign(**{"늘 같은 값(옛 중앙)": med})
        for c in ("해외 함께", "한국만", "평년 계절", "늘 같은 값(옛 중앙)"):
            e = (q[c] - q.실제).abs()
            ref = (q["평년 계절"] - q.실제).abs()
            lo, hi, p = boot(q.때, e - ref, 4000) if c != "평년 계절" else (0, 0, np.nan)
            out.append({"구간": nm, "방법": c, "n": len(q), "달": q.때.nunique(), "실제 여섯 달 안 회복(%)": (q.실제 <= 6).mean() * 100, "실제 중앙(달)": q.실제.median(), "평균 어긋남(달)": e.mean(), "한 달 안으로 맞힘(%)": (e <= 1).mean() * 100, "여섯 달 안 회복 여부 맞힘(%)": ((q[c] <= 6) == (q.실제 <= 6)).mean() * 100, "p(평년 계절 대비)": p})
    r = pd.DataFrame(out)
    r.to_csv(OUT / "recover14.csv", index=False)
    print(r.round(2).to_string())


if __name__ == "__main__":
    seg()
    recover()
