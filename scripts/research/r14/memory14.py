"""사건 기억(H3). 지금 살아 있는 사건과 닮은 옛 사건 뒤의 움직임을 찾아 특징으로 더한다.

    python memory14.py dev     # 2016~2021로 찾는 수(k)와 줄임(shrink) 고르기
    python memory14.py head    # frozen14.json의 설정으로 2022-01부터 -> mem14.parquet

여섯 비교: 기억 없음, 국내 사건, 해외 사건, 국내+해외 사건, 숫자만 닮은 때, 사건+숫자.
옛 사건의 결과는 그 결과가 공개된 뒤에만 쓴다(그해 1월 1일에 알려진 것까지). 같은 묶음의 사건은 합쳐서 한 번으로 센다.
배우는 자료, 식, 난수는 모두 같고 기억 특징만 다르다.
"""

import json
import sys

import numpy as np
import pandas as pd
from common14 import A, C, OUT, ape, log
from scipy.spatial import cKDTree
from transfer14 import BASE, FZ, GROUP, data, gapfix, table, tree, truth, weights

KIND = ("기억 없음", "국내 사건", "해외 사건", "국내+해외 사건", "숫자만", "사건+숫자")
NUM = ["c1", "c4", "c12", "c48", "m48", "norm", "U", "L", "volr", "range"]
LIVE = 8                                                                   # 공개 뒤 두 달까지 살아 있는 사건
ABROAD = {"pork": {"DE", "ES", "RU", "CN", "PL"}, "beef": {"US"}, "garlic": {"CN", "ES"}, "onion": {"CN", "IN"}}


def prepare(h: int = 1):
    f, X, _ = data(h)
    f = f.reset_index(drop=True)
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    U = np.nan_to_num(np.clip((f[f"U{h}"] / f.s).to_numpy(), -4, 4))
    from table14 import CH  # noqa: F401
    from transfer14 import MOVE
    cols = [*MOVE, "U", "S", "L", "volr", "range", "lvol", "ls", "store", "meat"]
    Q = pd.DataFrame(X, columns=cols)[NUM].fillna(0).to_numpy()
    sd = np.nanstd(Q, axis=0)
    Q = Q / sd
    ev = pd.read_parquet(OUT / "events14.parquet")
    ev["grp"] = ev.품목
    at = f.reset_index().set_index(["country", "item", "t"])["index"]
    rows = []                                                              # 사건 e가 난 줄의 t_e+a칸
    kr = f[f.country == "KR"].drop_duplicates("item").groupby("grp")["item"].apply(list).to_dict()
    for e in ev.itertuples():
        for it in kr.get(e.grp, []) if e.나라 == "KR" else [e.grp]:
            for a in range(LIVE + 1):
                rows.append((e.나라, it, e.t + a, e.종류, e.grp, a // 3, e.묶음))
        if e.나라 != "KR" and e.나라 in ABROAD.get(e.grp, ()):              # 한국 줄에 미치는 해외 사건
            for it in kr.get(e.grp, []):
                for a in range(LIVE + 1):
                    rows.append(("KR", it, e.t + a, "해외 " + e.종류, e.grp, a // 3, e.묶음))
    r = pd.DataFrame(rows, columns=["country", "item", "t", "kind", "grp", "a", "cl"])
    r["i"] = at.reindex(pd.MultiIndex.from_frame(r[["country", "item", "t"]])).to_numpy()
    r = r.dropna(subset=["i"]).astype({"i": int}).drop_duplicates(["i", "kind"])
    r["r"] = (y - U)[r.i]
    r["known"] = f.known.to_numpy()[r.i]
    r["src"] = np.where(r.country == "KR", "국내", "해외")
    return f, X, y, U, Q, r


def event_feature(r: pd.DataFrame, n: int, years, src: tuple, shrink: float, start) -> np.ndarray:
    """한국 줄마다: 살아 있는 사건들의 옛 같은 종류 평균(품목군 평균을 전체 평균 쪽으로 줄임), 표본 수, 흩어짐."""
    out = np.full((n, 3), np.nan)
    mine = r[r.country == "KR"]
    yr = mine.t // 48
    for y0 in years:
        p = r[(r.known < y0 * 48) & r.r.notna() & r.src.isin(src)]
        q = mine[yr == y0]
        if p.empty or q.empty:
            continue
        c1 = p.groupby(["kind", "grp", "a", "cl"]).r.mean().reset_index()
        c0 = p.groupby(["kind", "a", "cl"]).r.mean().reset_index()
        g0 = c0.groupby(["kind", "a"]).r.agg(["mean", "size", "std"]).reset_index()
        g0["m0"] = g0["mean"] * g0["size"] / (g0["size"] + shrink)
        g1 = c1.groupby(["kind", "grp", "a"]).r.agg(["mean", "size", "std"]).reset_index()
        z = q[["i", "kind", "grp", "a"]].merge(g0[["kind", "a", "m0", "size", "std"]], on=["kind", "a"], how="left").merge(g1, on=["kind", "grp", "a"], how="left", suffixes=("0", "1"))
        n1 = z.size1.fillna(0)
        z["m"] = (z["mean"].fillna(0) * n1 + z.m0.fillna(0) * shrink) / (n1 + shrink)
        z["n"] = z.size0.fillna(0)
        z["sd"] = z.std1.fillna(z.std0)
        a = z.groupby("i").agg(m=("m", "mean"), n=("n", "sum"), sd=("sd", "mean"))
        out[a.index.to_numpy()] = np.column_stack([a.m, np.log1p(a.n), a.sd])
    return out


def near_feature(f, y, U, Q, years, k: int, r: pd.DataFrame | None) -> np.ndarray:
    """숫자로 닮은 k곳의 뒤 움직임(평균, 흩어짐). r이 있으면 살아 있는 사건 종류가 같은 곳에서만 찾는다."""
    out = np.full((len(f), 2), np.nan)
    kr, t, known, ok = (f.country == "KR").to_numpy(), f.t.to_numpy(), f.known.to_numpy(), np.isfinite(y)
    res = y - U
    for y0 in years:
        me = np.where(kr & (t // 48 == y0))[0]
        if r is None:
            jobs = [(np.where(ok & (known < y0 * 48))[0], me)]
        else:
            jobs = [(g.i[(g.known < y0 * 48) & g.r.notna()].to_numpy(), g.i[(g.country == "KR") & (g.t // 48 == y0)].to_numpy()) for _, g in r.groupby("kind")]
        acc = np.zeros((len(f), 3))
        for pool, q in jobs:
            if len(pool) < 3 * k or not len(q):
                continue
            _, j = cKDTree(Q[pool]).query(Q[q], k=k, workers=1)
            v = res[pool][j]
            acc[q, 0] += v.mean(1)
            acc[q, 1] += v.std(1)
            acc[q, 2] += 1
        w = acc[:, 2] > 0
        out[w] = acc[w, :2] / acc[w, 2:]
    return out


def run(cfg: dict, years: range) -> pd.DataFrame:
    f, X, y, U, Q, r = prepare(1)
    allyr = range(2012, years[-1] + 1)
    k, sh = cfg["k"], cfg["shrink"]
    n = len(f)
    ev = {"국내 사건": event_feature(r, n, allyr, ("국내",), sh, None), "해외 사건": event_feature(r, n, allyr, ("해외",), sh, None), "국내+해외 사건": event_feature(r, n, allyr, ("국내", "해외"), sh, None)}
    num = near_feature(f, y, U, Q, allyr, k, None)
    both = np.column_stack([ev["국내+해외 사건"], num, near_feature(f, y, U, Q, allyr, k, r)])
    add = {"기억 없음": np.zeros((n, 0)), **ev, "숫자만": num, "사건+숫자": both}
    kr, ok = (f.country == "KR").to_numpy(), np.isfinite(y)
    live = np.zeros(n, bool)
    live[r.i[(r.country == "KR")].to_numpy()] = True
    doc = np.zeros(n, bool)
    doc[r.i[(r.country == "KR") & ~r.kind.isin(["저온", "고온", "가뭄", "큰비"])].to_numpy()] = True
    res = []
    for yr in years:
        a = ok & kr & (f.known < yr * 48).to_numpy()
        z = kr & (f.t // 48 == yr).to_numpy() & (f.t % 4 == 2).to_numpy()
        if not z.any():
            continue
        o = f.loc[z, ["country", "item", "grp", "t", "p", "s", "y"]].copy()
        o["사건 있음"], o["문서 사건"] = live[z], doc[z]
        v = weights(f, a, 1)
        for name, m in add.items():
            XX = np.column_stack([X, m])
            o[f"mem|{name}"] = np.mean([tree(XX, y, v, seed=q).predict(XX[z]) for q in (14, 15, 16)], axis=0) * o.s
        res.append(o)
    o = pd.concat(res, ignore_index=True)
    return gapfix(truth(o, 1), [c for c in o if c.startswith("mem|")])


def main(cmd: str) -> None:
    if cmd == "dev":
        for tag, cfg in {"k100 줄임5": {"k": 100, "shrink": 5}, "k300 줄임20": {"k": 300, "shrink": 20}, "k30 줄임2": {"k": 30, "shrink": 2}}.items():
            o = run(cfg, range(2014, 2022))
            t = table(o, A, 1)
            for x in t.itertuples():
                log("H3 사건 기억", f"{tag} {x.model}", "A", "MAPE63", x.all63)
            print(tag, "\n", t.round(3).to_string(), flush=True)
    else:
        o = run(json.load(open(FZ))["memory"], range(2014, 2027))
        o.to_parquet(OUT / "mem14.parquet")
        print(table(o, C, 1).round(3).to_string())
        for c in ("사건 있음", "문서 사건"):
            print(c, table(o[o[c]], C, 1).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
