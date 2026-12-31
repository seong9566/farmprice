"""H4. 돼지 6개월 해외 전이 후보의 약점 찾기. 식과 설정은 14차에서 고정한 그대로이고, 난수·나라·기간만 바꾼다.

    python transfer15.py seeds --h 6      # 난수 10벌: 국내 셋, 해외 셋 -> tr/seed_6.parquet
    python transfer15.py drop --part 0/3  # 나라를 하나씩 뺀 모델(6개월) -> tr/drop_0.parquet
    python transfer15.py score            # transfer15*.csv
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from common15 import (
    DEV1,
    DEV2,
    HEAD,
    KO,
    OUT,
    R,
    ape,
    boot,
    judge,
    without_top2,
)

sys.path.insert(0, str(R / "r14"))
import transfer14 as X
from common14 import month_of

X.H = {h: 4 * h - 2 for h in range(1, 14)}
X.TABLE = "table14L.parquet"
CFG = {**X.BASE, **json.load(open(X.FZ))["transfer"]}
TR = OUT / "tr"
YEARS = range(2015, 2027)
HP = (1, 3, 6, 9, 12)
REP = {"onion": "onion", "clove": "clove", "apple": "apple_rep", "pear": "pear_rep", "beef": "beef", "pork": "pork"}


def prep(h):
    f, x, _ = X.data(h)
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    sim = X.similar()
    d = pd.Series(list(zip(f.country, f.grp))).map(sim.to_dict()).to_numpy(float)
    return f, x, y, d


def three(f, x, y, d, a, z, kr, seed):
    """해외 셋: 함께, 해외 먼저, 비슷한 나라의 평균."""
    w = CFG["w_tree"]
    p1 = X.tree(x, y, X.weights(f, a, w), seed=seed).predict(x[z])
    b = X.tree(x, y, X.weights(f, a & ~kr, w), seed=seed)
    b0, u = np.zeros(len(x)), a & kr
    b0[u | z] = b.predict(x[u | z])
    b = b0
    p2 = b[z] + X.tree(x, y, X.weights(f, a & kr, 1), n=CFG["fine"], init=b, lr=0.03, seed=seed).predict(x[z])
    p3 = X.tree(x, y, X.weights(f, a & (kr | (d < CFG["sim"])), w), seed=seed).predict(x[z])
    return p1, p2, p3


def loop(h, body, years=YEARS):
    f, x, y, d = prep(h)
    kr = (f.country == "KR").to_numpy()
    res = []
    for yr in years:
        a = np.isfinite(y) & (f.known < yr * 48).to_numpy()
        z = kr & (f.t >= yr * 48).to_numpy() & (f.t < yr * 48 + 48).to_numpy() & (f.t % 4 == 2).to_numpy()
        o = f.loc[z, ["item", "t", "p", "s", "y"]].copy()
        for k, v in body(f, x, y, d, a, z, kr).items():
            o[k] = v * o.s
        res.append(o)
    o = pd.concat(res, ignore_index=True)
    o["goal"] = (month_of(o.t) + h).astype(str)
    return o


def seeds(h, reps):
    def body(f, x, y, d, a, z, kr):
        v, out = X.weights(f, a & kr, 1), {}
        for s in range(reps):
            out[f"kr{s}"] = sum(X.tree(x, y, v, seed=100 + 3 * s + j).predict(x[z]) for j in range(3)) / 3
            p = three(f, x, y, d, a, z, kr, 200 + s)
            out[f"gl{s}"] = sum(p) / 3
            for n, q in zip(("all", "first", "near"), p):
                out[f"{n}{s}"] = q
        return out
    loop(h, body).to_parquet(TR / f"seed_{h}.parquet")


def drop(k, n, h=6):
    def body(f, x, y, d, a, z, kr):
        cs = sorted(set(f.country) - {"KR"})[k::n]
        keep = (f["item"] == "pork").to_numpy() & z
        out = {}
        for c in cs:
            b = a & (f.country != c).to_numpy()
            p = np.full(len(f), np.nan)
            p[keep] = np.mean([sum(three(f, x, y, d, b, keep, kr, 200 + s)) / 3 for s in range(1)], axis=0)
            out[c] = p[z]
        return out
    o = loop(h, body, range(2021, 2027))
    o[o["item"] == "pork"].to_parquet(TR / f"drop_{k}.parquet")


def cold(h):
    """새 품목: 우리나라 자료에서 그 품목 갈래를 통째로 빼고, 열두 달보다 긴 과거가 있어야 나오는 특징도 가린 채 맞힌다. 갈래를 다섯으로 나눠 돌아가며 뺀다."""
    f, x, _ = X.data(h)
    x = np.array(x, copy=True)
    cols = [*X.MOVE, "U", "S", "L"]
    x[:, [k for k, c in enumerate(cols) if c in ("m144", "norm", "U", "S", "L") or (c[0] == "c" and int(c[1:]) > 48)]] = np.nan
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    kr = (f.country == "KR").to_numpy()
    g = f.grp.astype(str).to_numpy()
    gs = sorted(set(g[kr]))
    fold = {k: i % 5 for i, k in enumerate(np.random.default_rng(15).permutation(gs))}
    fo = np.array([fold.get(k, -1) for k in g])
    res = []
    for y0, y1 in ((2016, 2019), (2019, 2022), (2022, 2024), (2024, 2027)):
        a0 = np.isfinite(y) & (f.known < y0 * 48).to_numpy()
        for k in range(5):
            me = kr & (fo == k)
            z = me & (f.t >= y0 * 48).to_numpy() & (f.t < y1 * 48).to_numpy() & (f.t % 4 == 2).to_numpy()
            o = f.loc[z, ["item", "grp", "t", "p", "s", "y"]].copy()
            for n, m, w in (("국내 다른 품목", a0 & kr & ~me, 1), ("해외만", a0 & ~kr, 1), ("국내 다른 품목+해외", a0 & ~me, CFG["w_tree"])):
                o[n] = X.tree(x, y, X.weights(f, m, w), seed=15).predict(x[z]) * o.s
            o["그 품목도 배움(참고)"] = X.tree(x, y, X.weights(f, a0, CFG["w_tree"]), seed=15).predict(x[z]) * o.s
            res.append(o)
    o = pd.concat(res)
    o["goal"] = (month_of(o.t) + h).astype(str)
    o.to_parquet(TR / f"cold_{h}.parquet")


def score():
    """난수·기간·나라에 얼마나 기대는가. -> transfer15.csv(돼지), transfer15_items.csv, transfer15_year.csv, transfer15_drop.csv, transfer15_seed.csv, cold15.csv"""
    from price15 import refs, truth
    out, yrs, sd, its, cells = [], [], [], [], {}
    for h in HP:
        if not (TR / f"seed_{h}.parquet").exists():
            print("없음", h)
            continue
        o = pd.read_parquet(TR / f"seed_{h}.parquet")
        o["item"] = o["item"].astype(str)
        n = sum(c.startswith("gl") for c in o)
        o["국내"], o["해외"] = o.p + o[[f"kr{i}" for i in range(n)]].mean(axis=1), o.p + o[[f"gl{i}" for i in range(n)]].mean(axis=1)
        for i in ("pork", "beef", "onion", "clove", "apple", "pear"):
            y, q = truth(i), o[o["item"] == REP[i]].copy()
            q["act"] = y.reindex(pd.PeriodIndex(q.goal, freq="M")).to_numpy()
            r = refs(i)
            r = r[r.h == h].assign(goal=lambda z: z.g.astype(str)).drop_duplicates("goal").set_index("goal")
            q["r12"] = r.r12.reindex(q.goal).to_numpy()
            q = q[q.act.notna()]
            for per, (a, b) in {"개발 앞": DEV1, "개발 뒤": DEV2, "평가": HEAD, "평가 앞(2022~2024-06)": ("2022-01", "2024-06"), "평가 뒤(2024-07~)": ("2024-07", "2026-11")}.items():
                v = q[q.goal.between(a, b)]
                if len(v) < 6:
                    continue
                for ref in ("국내", "r12"):
                    w = v[v[ref].notna()]
                    if len(w) < 6:
                        continue
                    j = judge(w["해외"], w[ref], w.act, w.goal, 1 if h == 1 else 6)
                    out.append({"품목": KO[i], "몇 달 뒤": h, "기간": per, "견준 것": {"국내": "국내만 배운 같은 모델", "r12": "12차" if h in (3, 1, 6) else "14차 장기 모델(함께 배움)"}[ref], "달 수": j["n"], "해외 전이(%)": j["cand"], "견준 것(%)": j["ref"], "줄어든 폭(%)": j["gain_pct"], "p": j["p"], "이긴 해": j["years_won"], "가장 좋은 두 달 빼면(%)": without_top2(w["해외"], w[ref], w.act, w.goal)})
            v = q[q.goal >= "2016-01"]
            for yr, w in v.groupby(v.goal.str[:4]):
                yrs.append({"품목": KO[i], "몇 달 뒤": h, "해": yr, "달 수": len(w), "해외 전이(%)": ape(w["해외"], w.act).mean(), "국내만(%)": ape(w["국내"], w.act).mean(), "12차(9·12개월은 14차 장기)(%)": ape(w.r12, w.act).mean()})
            v = q[q.goal.between(*HEAD)]
            for k in range(n):
                sd.append({"품목": KO[i], "몇 달 뒤": h, "난수": k, "국내": ape(v.p + v[f"kr{k}"], v.act).mean(), "해외 셋": ape(v.p + v[f"gl{k}"], v.act).mean(), **{t: ape(v.p + v[f"{c}{k}"], v.act).mean() for c, t in (("all", "함께"), ("first", "해외 먼저"), ("near", "비슷한 나라"))}})
        v = o[o.goal.between(*HEAD) & o.y.notna()]
        a, b = ape(v["해외"], v.p + v.y), ape(v["국내"], v.p + v.y)
        t = pd.DataFrame({"i": v["item"], "g": v.goal, "a": a, "b": b})
        for i, w in t.groupby("i"):
            if len(w) >= 24:
                its.append({"가격": i, "몇 달 뒤": h, "달 수": len(w), "해외 전이(%)": w.a.mean(), "국내만(%)": w.b.mean(), "줄어든 폭(%)": (1 - w.a.mean() / w.b.mean()) * 100})
                cells[(h, i)] = w.set_index("g").eval("a - b") / w.b.mean()
    pd.DataFrame(out).to_csv(OUT / "transfer15.csv", index=False)
    pd.DataFrame(yrs).to_csv(OUT / "transfer15_year.csv", index=False)
    pd.DataFrame(sd).to_csv(OUT / "transfer15_seed.csv", index=False)
    it = pd.DataFrame(its)
    # 여러 칸 가운데 가장 좋은 칸을 골랐다는 몫: 여섯 달 묶음의 부호를 함께 뒤집어(품목 사이의 묶임은 그대로) 가장 큰 t를 만든다
    M = pd.DataFrame(cells)
    B = (pd.PeriodIndex(M.index, freq="M").map(lambda m: m.ordinal)) // 6
    G = M.groupby(np.asarray(B)).sum().to_numpy(), M.groupby(np.asarray(B)).count().to_numpy()
    tt = lambda s: (s[:, None] * G[0]).sum(0) / np.sqrt((G[0] ** 2).sum(0))
    rng, obs = np.random.default_rng(15), tt(np.ones(len(G[0])))
    nul = np.array([tt(rng.choice([-1.0, 1.0], len(G[0]))).min() for _ in range(5000)])
    it["고른 몫을 뺀 p"] = [float((nul <= obs[list(M.columns).index((h, i))]).mean()) for i, h in zip(it["가격"], it["몇 달 뒤"])]
    it.to_csv(OUT / "transfer15_items.csv", index=False)
    d = pd.concat([pd.read_parquet(TR / f"drop_{k}.parquet").set_index(["item", "t", "goal", "p", "s", "y"]) for k in range(3)], axis=1).reset_index()
    y = truth("pork").reindex(pd.PeriodIndex(d.goal, freq="M")).to_numpy()
    s6 = pd.read_parquet(TR / "seed_6.parquet")
    s6 = s6[s6["item"].astype(str) == "pork"].set_index("t")
    k = np.isfinite(y) & (d.goal >= HEAD[0]).to_numpy()
    base = ape((s6.p + s6.gl0).reindex(d.t).to_numpy()[k], y[k]).mean()
    c = [c for c in d if len(c) == 2 and c.isupper()]
    dr = pd.DataFrame([{"뺀 나라": n, "오차(%)": ape((d.p + d[n])[k], y[k]).mean(), "모두 넣었을 때(%)": base} for n in c])
    dr["나빠진 폭(%p)"] = dr["오차(%)"] - base
    dr.sort_values("나빠진 폭(%p)", ascending=False).to_csv(OUT / "transfer15_drop.csv", index=False)
    cs = []
    for h in (1, 3):
        z = pd.read_parquet(TR / f"cold_{h}.parquet")
        z = z[z.y.notna() & z.s.notna()]
        for per, (a, b) in {"개발": (DEV1[0], DEV2[1]), "평가": HEAD}.items():
            v = z[z.goal.between(a, b)]
            nv = ape(v.p, v.p + v.y)
            r = {"몇 달 뒤": h, "기간": per, "예측 수": len(v), "지금 값 그대로": nv.mean()}
            for n in ("국내 다른 품목", "해외만", "국내 다른 품목+해외", "그 품목도 배움(참고)"):
                e = ape(v.p + v[n], v.p + v.y)
                r[n] = e.mean()
                r[n + " p"] = boot(v.goal, e - nv)[2]
            r["해외를 더한 몫 p"] = boot(v.goal, ape(v.p + v["국내 다른 품목+해외"], v.p + v.y) - ape(v.p + v["국내 다른 품목"], v.p + v.y))[2]
            cs.append(r)
    pd.DataFrame(cs).to_csv(OUT / "cold15.csv", index=False)
    t = pd.DataFrame(out)
    print(t[(t.품목 == "돼지")].round(2).to_string())
    print(t[t.기간 == "평가"].round(2).to_string())
    print(pd.DataFrame(yrs).query("품목 == '돼지' and `몇 달 뒤` == 6").round(2).to_string())
    print(pd.DataFrame(sd).query("품목 == '돼지'").groupby("몇 달 뒤").describe().T.round(2).to_string()[:2500])
    print(dr.sort_values("나빠진 폭(%p)").round(3).to_string())
    print(it.sort_values("고른 몫을 뺀 p").head(12).round(3).to_string(), it.groupby("몇 달 뒤")["줄어든 폭(%)"].agg(["mean", "median", lambda x: (x > 0).mean()]))
    print(pd.DataFrame(cs).round(3).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--h", type=int, default=6)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--part", default="0/3")
    A = ap.parse_args()
    if A.cmd == "seeds":
        seeds(A.h, A.n)
    if A.cmd == "cold":
        cold(A.h)
    if A.cmd == "score":
        score()
    if A.cmd == "drop":
        k, n = map(int, A.part.split("/"))
        drop(k, n)
