"""H4. 돼지 6개월 해외 전이 후보의 약점 찾기. 식과 설정은 14차에서 고정한 그대로이고, 난수·나라·기간만 바꾼다.

    python transfer15.py seeds --h 6      # 난수 10벌: 국내 셋, 해외 셋 -> tr/seed_6.parquet
    python transfer15.py drop --part 0/3  # 나라를 하나씩 뺀 모델(6개월) -> tr/drop_0.parquet
    python transfer15.py score            # transfer15*.csv
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from common15 import DEV1, DEV2, HEAD, KO, OUT, R, ape, boot, full, judge, log, without_top2

sys.path.insert(0, str(R / "r14"))
import transfer14 as X  # noqa: E402
from common14 import month_of  # noqa: E402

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--h", type=int, default=6)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--part", default="0/3")
    A = ap.parse_args()
    if A.cmd == "seeds":
        seeds(A.h, A.n)
    if A.cmd == "drop":
        k, n = map(int, A.part.split("/"))
        drop(k, n)
