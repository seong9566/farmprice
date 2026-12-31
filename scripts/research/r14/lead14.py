"""해외 가격이 한국보다 먼저 움직이나(부6)와 나라마다의 기여.

    python lead14.py lead       # lead14.csv: 자기 과거만 쓴 릿지 대 해외 같은 품목의 지난 변화를 더한 릿지(표본 밖), 거꾸로 방향도
    python lead14.py country    # country14.csv: 한국 + 한 나라로 배운 모델(63개 가격 다음 달)
"""

import sys

import numpy as np
import pandas as pd
from common14 import A, C, OUT, ape, boot, holm, month_of
from transfer14 import BASE, GROUP, data, tree, truth, weights


def lead() -> None:
    f = pd.read_parquet(OUT / "table14.parquet", columns=["country", "item", "t", "p", "c1", "c4", "c12", "norm", "m48", "U1", "y1", "U3", "y3", "lag"])
    f["grp"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])
    kr = f[(f.country == "KR")]
    rows = []
    own = ["c1", "c4", "c12", "norm", "m48", "U"]
    for g in sorted(set(kr.grp.dropna()) & set(f.grp[f.country != "KR"])):
        main = {"onion": "onion", "garlic": "clove", "apple": "apple_rep", "pear": "pear_rep"}.get(g) or kr[kr.grp == g].groupby("item").size().idxmax()
        K = kr[kr["item"] == main].set_index("t")
        for c in sorted(f.country[(f.grp == g) & (f.country != "KR")].unique()):
            F = f[(f.country == c) & (f["item"] == g)].set_index("t")
            for way, X, Y in (("해외가 한국을", F, K), ("한국이 해외를", K, F)):
                for h in (1, 3):
                    lag = int(X.lag.iloc[0])
                    q = Y[[*own[:-1], f"U{h}", f"y{h}"]].rename(columns={f"U{h}": "U", f"y{h}": "y"})
                    q["y"] -= q.U.fillna(0)
                    z = X[["c4", "c12", "norm"]].shift(0).copy()
                    z.index = z.index + (lag - 1)                                # 공개가 늦은 만큼 뒤에야 씀
                    q = q.join(z[~z.index.duplicated()].add_prefix("f_"), how="inner")
                    q = q[(q.index % 4 == 2) & q.y.notna()].fillna({c_: 0 for c_ in [*own, "f_c4", "f_c12", "f_norm"]})
                    if len(q) < 72:
                        continue
                    yr = q.index.to_numpy() // 48
                    e0, e1, b = [], [], []
                    for y in np.unique(yr):
                        a, t = (q.index < y * 48 - {1: 6, 3: 14}[h]), yr == y
                        if a.sum() < 48:
                            continue
                        for cols, out in ((own, e0), (own + ["f_c4", "f_c12", "f_norm"], e1)):
                            M = q.loc[a, cols].to_numpy()
                            sd = M.std(0) + 1e-6
                            w = np.linalg.solve((M / sd).T @ (M / sd) + 20 * np.eye(len(cols)), (M / sd).T @ q.y[a].clip(-1, 1))
                            out += list(np.abs(q.y[t] - (q.loc[t, cols].to_numpy() / sd) @ w))
                        b += list(month_of(q.index[t]).astype(str))
                    if len(b) < 24:
                        continue
                    e0, e1 = np.array(e0), np.array(e1)
                    k = pd.PeriodIndex(b, freq="M").map(lambda m: m.ordinal // (1 if h == 1 else 6))
                    lo, hi, p = boot(k, e1 - e0, 4000)
                    rows.append({"방향": way, "품목": g, "한국 줄": main, "나라": c, "h": h, "n": len(e0), "자기만": e0.mean() * 100, "해외 더함": e1.mean() * 100, "준 몫(%)": (1 - e1.mean() / e0.mean()) * 100, "p": p, "같은 달 상관": K.c4.corr(F.c4)})
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for w in r.방향.unique():
        i = r.방향 == w
        r.loc[i, "p_holm"] = holm(r.p[i])
    r.to_csv(OUT / "lead14.csv", index=False)
    print(r.groupby(["방향", "h"]).agg(짝=("n", "size"), 나아진=("준 몫(%)", lambda s: (s > 0).mean() * 100), 평균=("준 몫(%)", "mean"), 유의=("p", lambda s: (s < 0.05).sum()), 보정뒤=("p_holm", lambda s: (s < 0.1).sum())).round(2).to_string())
    print(r[r.방향 == "해외가 한국을"].sort_values("p").head(15).round(3).to_string())


def country() -> None:
    from joblib import Parallel, delayed
    f, X, _ = data(1)
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    ok, kr = np.isfinite(y), (f.country == "KR").to_numpy()
    cs = [c for c, n in f.country.value_counts().items() if c != "KR" and n > 2500]
    jobs = [("한국만", None), *[(c, c) for c in cs], ("모두", "모두")]

    def job(name, c, yr):
        a = ok & (f.known < yr * 48).to_numpy()
        z = kr & (f.t // 48 == yr).to_numpy() & (f.t % 4 == 2).to_numpy()
        if not z.any():
            return None
        m = a & (kr if c is None else (kr | (f.country == c).to_numpy()) if c != "모두" else True)
        o = f.loc[z, ["country", "item", "grp", "t", "p", "s", "y"]].copy()
        o["q"] = np.mean([tree(X, y, weights(f, m, 0.3), seed=s).predict(X[z]) for s in (14, 15)], axis=0) * o.s
        return o.assign(name=name)
    r = Parallel(n_jobs=4)(delayed(job)(n, c, yr) for yr in range(2018, 2027) for n, c in jobs)
    o = truth(pd.concat([x for x in r if x is not None], ignore_index=True), 1)
    o = o[o.actual.notna()]
    o["e"] = ape(o.p + o.q + 0.5 * (o.now - o.p).fillna(0), o.actual)
    o.to_parquet(OUT / "country14.parquet")
    P = o.pivot_table(index=["item", "grp", "goal"], columns="name", values="e").reset_index()
    rows = []
    for c in [*cs, "모두"]:
        for per, nm in ((A, "2018~2021"), (C, "2022~2026-11")):
            q = P[P.goal.between(*per)]
            lo, hi, p = boot(q.goal, q[c] - q["한국만"], 4000)
            by = q.groupby("item")[[c, "한국만"]].mean()
            rows.append({"나라": c, "기간": nm, "한국만": q["한국만"].mean(), "더한 뒤": q[c].mean(), "준 몫(%)": (1 - q[c].mean() / q["한국만"].mean()) * 100, "p": p, "나빠진 가격(%)": (by[c] > by["한국만"]).mean() * 100, "5% 넘게 나빠진 가격": int((by[c] > 1.05 * by["한국만"]).sum()), **{i: (1 - by.loc[k, c] / by.loc[k, "한국만"]) * 100 for i, k in (("양파", "onion"), ("깐마늘", "clove"), ("사과", "apple_rep"), ("배", "pear_rep"), ("한우", "beef"), ("돼지", "pork"))}})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "country14.csv", index=False)
    print(t.round(2).to_string())


if __name__ == "__main__":
    {"lead": lead, "country": country}[sys.argv[1]]()
