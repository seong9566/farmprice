"""장기 예측(부9). 한 달부터 열세 달 뒤까지, 그리고 다음 해 월별·연평균.

    python long14.py table          # table14L.parquet (정답을 1~13달 뒤 모두로)
    python long14.py fit --h 7      # long_7.parquet
    python long14.py score          # long14_h.csv(시점별), annual14.csv(다음 해), long14_scen.csv(시나리오), long14_update.csv(갱신)
"""

import argparse
import json

import numpy as np
import pandas as pd
import table14 as T
import transfer14 as X
from common14 import C, KO, OUT, W, ape, holm, judge, month_of

T.H = X.H = {h: 4 * h - 2 for h in range(1, 14)}
X.TABLE = "table14L.parquet"
KINDS = ("한국만", "해외만", "함께")
REP = {"onion": "onion", "clove": "clove", "apple": "apple_rep", "pear": "pear_rep", "beef": "beef", "pork": "pork"}


def fit(h: int) -> None:
    cfg = {**X.BASE, **json.load(open(X.FZ))["transfer"]}
    o = X.run(h, range(2015, 2027), cfg, ("tree",), KINDS)
    o["계절"] = X.data(h)[0].set_index(["country", "item", "t"])[f"U{h}"].reindex(pd.MultiIndex.from_frame(o[["country", "item", "t"]])).fillna(0).to_numpy()
    o.assign(h=h).to_parquet(OUT / f"long_{h}.parquet")


def quant(d: pd.DataFrame, c: str) -> pd.DataFrame:
    """열두 달 뒤의 범위와 시나리오: 정답이 나온 해들의 오차를 줄마다의 평소 크기(s)로 나눠 모두 모은 분포."""
    d = d.sort_values("t").reset_index(drop=True)
    z = ((d.y - d[c]) / d.s).to_numpy()
    kn = d.t.to_numpy() + 4 * d.h.to_numpy() + 6
    out = np.full((len(d), 5), np.nan)
    for t in np.unique(d.t):
        a, j = (kn < t) & np.isfinite(z), np.flatnonzero(d.t == t)
        if a.sum() > 400:
            out[j] = d[c].to_numpy()[j][:, None] + np.quantile(z[a], [0.1, 0.25, 0.5, 0.75, 0.9])[None] * d.s.to_numpy()[j][:, None]
    return d.assign(lo80=out[:, 0], lo50=out[:, 1], mid=out[:, 2], hi50=out[:, 3], hi80=out[:, 4])


def score() -> None:
    L = pd.concat([pd.read_parquet(OUT / f"long_{h}.parquet") for h in range(1, 14)], ignore_index=True)
    L["goal"] = (month_of(L.t) + L.h).astype(str)
    v = L[L.goal.between(*C) & L.y.notna()].dropna(subset=[f"tree|{k}" for k in KINDS])    # 특징이 빈 몇 줄은 모두 같이 뺌
    cols = {"지금 가격": None, "평년 계절": "계절", **{k: f"tree|{k}" for k in KINDS}}
    rows = []
    for h, g in v.groupby("h"):
        for grp, q in {"63개 가격": g, **{KO[i]: g[g["item"] == k] for i, k in REP.items()}}.items():
            e = {n: ape(q[c] if c else 0 * q.y, q.y) for n, c in cols.items()}
            j = judge(q["tree|함께"], q["tree|한국만"], q.y, q.goal, 6 if h >= 3 else 1)
            rows.append({"달 뒤": h, "대상": grp, "n": len(q), **{n: x.mean() for n, x in e.items()}, "해외 효과(%)": j["gain_pct"], "p": j["p"]})
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    k = r.대상 == "63개 가격"
    r.loc[k, "p_holm"] = holm(r.p[k])
    r.to_csv(OUT / "long14_h.csv", index=False)
    print(r[k].round(2).to_string())
    # 다음 해 월별과 연평균: 11월 22일에 한 번에 낸 예측
    a = pd.read_parquet(W / "r13/annual13_pred.parquet")
    q = L[(pd.PeriodIndex(month_of(L.t)).month == 11) & L["item"].isin(REP.values())].copy()
    q["item"] = q["item"].replace({v: k for k, v in REP.items()})
    q["month"], q["yr0"] = q.goal, pd.PeriodIndex(month_of(q.t)).year + 1         # 전년 11월에 낸 것만(그해 11월의 한 달 앞 예측과 섞지 않음)
    q = q[q.goal.str[:4].astype(int) == q.yr0]
    for c in KINDS:
        q[c] = q.p + q[f"tree|{c}"]
    m = a.merge(q[["item", "month", *KINDS]], on=["item", "month"], how="left", validate="one_to_one")
    m["반반"] = (m["함께"] + m.oper) / 2
    out = []
    for per, lo in (("2020~2026", 2020), ("2022~2026", 2022)):
        for i, g in m[(m.yr >= lo) & m.actual.notna()].groupby("item"):
            for kind in ("월별", "연평균"):
                z = g if kind == "월별" else g.groupby("yr")[["oper", "last", "normal", "last_year", "r13", "actual", *KINDS, "반반"]].agg(lambda s: np.log(np.exp(s).mean()) if s.notna().any() else np.nan).reset_index()
                w = z.dropna(subset=["함께"]) if z["함께"].notna().any() else z
                x = {"품목": KO.get(i, i), "기간": per, "종류": kind, "n": len(w), "12차": ape(w.oper, w.actual).mean(), "13차": ape(w.r13, w.actual).mean(), "마지막 값": ape(w["last"], w.actual).mean(), "평년": ape(w.normal, w.actual).mean()}
                if w["함께"].notna().any():
                    j = judge(w["함께"], w.oper, w.actual, w.yr.astype(str) + "-01")
                    x |= {c: ape(w[c], w.actual).mean() for c in (*KINDS, "반반")} | {"준 몫(%)": j["gain_pct"], "p": j["p"]}
                out.append(x)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "annual14.csv", index=False)
    m.to_parquet(OUT / "annual14_pred.parquet")
    print(t.round(2).to_string())
    # 갱신: 같은 목표 달을 12·9·6·3·2·1달 앞에서 낸 예측
    u = v[v["item"].isin(REP.values())]
    k = u.groupby(["item", "goal"]).h.nunique()
    u = u.set_index(["item", "goal"]).loc[k[k == 13].index].reset_index()
    u = pd.DataFrame({"품목": u["item"].replace({v: KO[k] for k, v in REP.items()}), "h": u.h, "e": ape(u["tree|함께"], u.y)}).pivot_table(index="품목", columns="h", values="e")
    u.to_csv(OUT / "long14_update.csv")
    print(u.round(1).to_string())
    # 시나리오(크게 오름, 비슷, 크게 내림)와 80% 범위
    res = []
    for h in (3, 6, 9, 12):
        d = quant(L[(L.h == h) & L.y.notna()], "tree|함께")
        d = d[d.goal.between(*C) & d.lo80.notna()]
        base = L[(L.h == h) & L.y.notna() & (L.goal < C[0])]
        for grp, g in {"63개 가격": d, **{KO[i]: d[d["item"] == k] for i, k in REP.items()}}.items():
            P = g[["lo80", "lo50", "mid", "hi50", "hi80"]].to_numpy()
            def cdf(x):
                w1, w2 = P[:, 1] - P[:, 0], P[:, 4] - P[:, 3]
                return np.array([np.interp(x, np.r_[p[0] - w * 1.5 - 1e-6, p, p[4] + z * 1.5 + 1e-6], [0, .1, .25, .5, .75, .9, 1]) for p, w, z in zip(P, w1, w2)])
            up, dn = 1 - cdf(np.log(1.1)), cdf(np.log(0.9))
            y = np.where(g.y > np.log(1.1), 2, np.where(g.y < np.log(0.9), 0, 1))
            pr = np.column_stack([dn, 1 - up - dn, up])
            b = base if grp == "63개 가격" else base[base["item"].isin(g["item"].unique())]
            f = np.array([(b.y < np.log(0.9)).mean(), 0, (b.y > np.log(1.1)).mean()])
            f[1] = 1 - f.sum()
            one = np.eye(3)[y]
            res.append({"달 뒤": h, "대상": grp, "n": len(g), "80% 포함": ((g.y >= g.lo80) & (g.y <= g.hi80)).mean() * 100, "80% 폭": (np.exp(g.hi80) - np.exp(g.lo80)).mean() * 100, "50% 포함": ((g.y >= g.lo50) & (g.y <= g.hi50)).mean() * 100, "세 갈래 맞힘(%)": (pr.argmax(1) == y).mean() * 100, "늘 가장 흔한 갈래": (y == f.argmax()).mean() * 100, "Brier": ((pr - one) ** 2).sum(1).mean(), "Brier 평소 비율": ((f - one) ** 2).sum(1).mean()})
    s = pd.DataFrame(res)
    s.to_csv(OUT / "long14_scen.csv", index=False)
    print(s.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("table", "fit", "score"))
    ap.add_argument("--h", type=int)
    a = ap.parse_args()
    {"table": lambda: T.main("table14L.parquet"), "fit": lambda: fit(a.h), "score": score}[a.cmd]()
