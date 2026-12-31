"""양파: 생산량 전망으로 정한 '그 연산의 평균 가격'을 달마다의 예측에 섞으면 나아지나(탐색). -> anchor15.csv, anchor15_pred.parquet, season15_test.csv

목표 달이 7월~이듬해 3월이고, 기준일에 그 연산의 생산량 전망(5월 월보부터) 또는 통계(7월 25일부터)가 있을 때만 바꾼다. 나머지는 12차 그대로.
값 = 연산 평균 전망 + 그 연산 안에서의 평년 모양(앞 다섯 연산). 무게 w는 2016~2021에서 고른다.
"""

import itertools
import sys

import numpy as np
import pandas as pd
from common15 import (
    DEV,
    DEV1,
    DEV2,
    HEAD,
    OUT,
    P,
    R,
    W,
    ape,
    holm,
    judge,
    log,
    origin,
    state,
    without_top2,
)

sys.path.insert(1, str(R / "r11"))
import onionfc11 as F
from price15 import refs, truth


def anchor(o, c, x):
    """기준일 o에 보는 연산 c의 7~3월 평균 로그 가격과 평년 모양."""
    day = origin(o)
    q = np.log(F.stats().q)
    e, _, src = F.supply(c, day)
    if src not in ("통계청 생산량", "월보 생산량 전망"):
        return None
    sea = {k: x[P(f"{k}-07") : P(f"{k + 1}-03")] for k in range(2010, c)}
    v = pd.Series({k: np.log(np.exp(z).mean()) for k, z in sea.items() if z[: o - 1].notna().sum() == 9})
    if c - 1 not in v.index:                                                     # 지난 연산이 다 끝나지 않았으면 안 씀
        return None
    tr = pd.DataFrame({"x": q.diff(), "y": v.diff()}).loc[: c - 1].dropna()
    if len(tr) < 4:
        return None
    Z = np.column_stack([np.ones(len(tr)), tr.x])
    A = np.diag([1.0, 0.05])
    a, b = np.linalg.solve(Z.T @ Z + A, Z.T @ tr.y + A @ [0, -1.5])
    # 전망은 '직전 다섯 해 평균의 비'이므로 지난해 대비로 바꾼다
    base = np.log(F.stats().q.loc[c - 5 : c - 1].mean())
    shape = {m: np.mean([sea[k][P(f"{k if m >= 7 else k + 1}-{m:02d}")] - v[k] for k in v.index[-5:]]) for m in (7, 8, 9, 10, 11, 12, 1, 2, 3)}
    return v[c - 1] + a + b * (e + base - q[c - 1]), shape


def monthly():
    s = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    s = s[s.key.astype(str) == "onion"].set_index("date").x
    return np.log(np.exp(s).groupby(s.index.to_period("M")).mean()).asfreq("M")


def one(o, h):
    """실전용: 기준 달 o에서 h달 뒤의 닻 값(로그). 걸리지 않는 달이면 None."""
    g = o + h
    z = anchor(o, g.year if g.month >= 7 else g.year - 1, monthly()) if g.month in (7, 8, 9, 10, 11, 12, 1, 2, 3) else None
    return z[0] + z[1][g.month] if z else None


def main():
    x, full = truth("onion"), monthly()
    d = refs("onion")
    rows = []
    for r in d.itertuples():
        g, o = r.g, r.g - r.h
        c = g.year if g.month >= 7 else g.year - 1
        z = anchor(o, c, full) if g.month in (7, 8, 9, 10, 11, 12, 1, 2, 3) and o >= P("2015-05") else None
        rows.append({"h": r.h, "g": g, "goal": str(g), "r12": r.r12, "y": x.get(g, np.nan), "anc": z[0] + z[1][g.month] if z else np.nan})
    t = pd.DataFrame(rows)
    for w in (0.25, 0.5, 0.75):
        t[f"w{w}"] = np.where(t.anc.notna(), (1 - w) * t.r12 + w * t.anc, t.r12)
    t.drop(columns="g").to_parquet(OUT / "anchor15_pred.parquet")
    pick, rows = {}, []
    for h, q in t[t.y.notna()].groupby("h"):
        e = lambda c, p: ape(*[q[q.goal.between(*p)][k] for k in (c, "y")]).mean()
        ok = [c for c in ("w0.25", "w0.5", "w0.75") if e(c, DEV1) <= e("r12", DEV1) and e(c, DEV2) <= e("r12", DEV2) and e(c, DEV) < 0.98 * e("r12", DEV)]
        pick[h] = min(ok, key=lambda c: e(c, DEV)) if ok else "r12"
        for n, p in (("개발", DEV), ("평가", HEAD)):
            v = q[q.goal.between(*p)]
            for c in ("w0.25", "w0.5", "w0.75"):
                j = judge(v[c], v.r12, v.y, v.goal, 6 if h >= 3 else 1)
                m = v.anc.notna()
                rows.append({"기간": n, "h": h, "무게": c, "고른 것": c == pick[h], "바뀐 줄": int(m.sum()), **j, "drop2": without_top2(v[c], v.r12, v.y, v.goal), "바뀐 줄만 12차": ape(v.r12[m], v.y[m]).mean(), "바뀐 줄만 새 값": ape(v[c][m], v.y[m]).mean()})
                log("A 양파 생산량 닻", f"h{h} {c}", n, "MAPE", j["cand"])
    r = pd.DataFrame(rows)
    k = (r.기간 == "평가") & r["고른 것"]
    r.loc[k, "p_holm"] = holm(r.p[k])
    r["state"] = [state(z, z["p_holm"], z["drop2"]) if z["p_holm"] == z["p_holm"] else "참고" for z in r.to_dict("records")]
    r.to_csv(OUT / "anchor15.csv", index=False)
    print(pick)
    print(r[["기간", "h", "무게", "고른 것", "n", "바뀐 줄", "ref", "cand", "gain_pct", "p", "drop2", "바뀐 줄만 12차", "바뀐 줄만 새 값", "state"]].round(2).to_string())
    # 연산 평균 가격: 부호 뒤집기 정확 검정
    e = pd.read_csv(OUT / "season15_rows.csv")
    out = []
    for i, c in (("onion", "관측 월보 전망"), ("clove", "실제 생산량+14차"), ("apple", "실제 생산량+14차"), ("pear", "실제 생산량+14차")):
        v = e[(e["item"] == i) & (e.연산 >= 2016)].dropna(subset=["14차 장기 모델", c])
        D = ape(v["14차 장기 모델"], v.actual) - ape(v[c], v.actual)
        D = np.asarray(D)
        S = np.array(list(itertools.product((1, -1), repeat=len(D))))
        out.append({"item": i, "모델": c, "연산 수": len(D), "14차": ape(v["14차 장기 모델"], v.actual).mean(), "새 값": ape(v[c], v.actual).mean(), "이긴 해": int((D > 0).sum()), "p(부호 뒤집기)": float((np.abs((S * D).mean(1)) >= abs(D.mean()) - 1e-12).mean()), "가장 좋은 해 빼고 이득": float(np.delete(D, D.argmax()).mean())})
    print(pd.DataFrame(out).round(3).to_string())
    pd.DataFrame(out).to_csv(OUT / "season15_test.csv", index=False)


if __name__ == "__main__":
    main()
