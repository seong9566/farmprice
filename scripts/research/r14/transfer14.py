"""국가 간 전이 학습(H1, 부9). 같은 특징, 같은 식에서 배우는 자료만 바꾼다.

    python transfer14.py dev --h 1      # 2016~2021 한국 채점으로 설정 고르기 -> tr_dev_1.csv
    python transfer14.py head --h 1     # frozen14.json의 설정으로 2022-01부터 -> tr_1.parquet
    python transfer14.py unseen         # 평가 E: 한 나라를 빼고 배워 그 나라를 예측

해마다 1월 1일에 다시 배우고, 그때까지 정답이 공개된 줄만 쓴다. 한국 줄의 무게 합과 해외 줄의 무게 합의 비가 w다. 나라 안에서는 줄마다 같은 무게를 준다.
"""

from __future__ import annotations

import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from common14 import A, C, HERE, OUT, W, ape, log, month_of
from global14 import MEAT, STORE
from table14 import CH, H

FZ = HERE / "frozen14.json"
MOVE = [*(f"c{k}" for k in CH), "m4", "m13", "m48", "m144", "norm"]
GROUP = {"onion": "onion", "onion_new": "onion", "clove": "garlic", "bulb_daeseo": "garlic", "bulb_hanji": "garlic", "bulb_nanji": "garlic", "apple": "apple", "apple_rep": "apple", "apple_hongro": "apple", "apple_tsugaru": "apple", "pear": "pear", "pear_rep": "pear", "pear_wonhwang": "pear", "beef": "beef", "pork": "pork", "potato": "potato", "sweetpotato": "sweetpotato", "tomato": "tomato", "cherry": "tomato", "cherry_daechu": "tomato", "cherry_old": "tomato", "cucumber_chwi": "cucumber", "cucumber_dadagi": "cucumber", "cucumber_gasi": "cucumber", "aehobak": "zucchini", "eggplant": "eggplant", "carrot": "carrot", "radish": "radish", "radish_fall": "radish", "radish_highland": "radish", "radish_spring": "radish", "radish_winter": "radish", "baechu": "cabbage", "baechu_fall": "cabbage", "baechu_highland": "cabbage", "baechu_spring": "cabbage", "baechu_winter": "cabbage", "yangbaechu": "cabbage", "spinach": "spinach", "lettuce_green": "lettuce", "lettuce_red": "lettuce", "paprika": "pepper", "pepper_cheongyang": "chilli", "pepper_green": "chilli", "pepper_kkwari": "chilli", "pepper_oimat": "chilli", "daepa": "green_onion", "jjokpa": "green_onion", "citrus": "citrus", "citrus_noji": "citrus", "citrus_old": "citrus", "citrus_siseol": "citrus", "grape": "grape", "grape_campbell": "grape", "grape_geobong": "grape", "grape_mba": "grape", "grape_shine": "grape", "strawberry": "strawberry", "watermelon": "watermelon", "chamoe": "melon", "peach": "peach", "rice": "rice", "persimmon": "plum"}
NEAR = {"onion": {"onion", "shallot", "garlic", "potato"}, "garlic": {"garlic", "onion", "ginger"}, "apple": {"apple", "pear"}, "pear": {"pear", "apple"}, "beef": {"beef", "pork"}, "pork": {"pork", "beef"}, "zucchini": {"zucchini", "cucumber", "pumpkin", "gourd"}, "lettuce": {"lettuce", "spinach", "cabbage"}, "spinach": {"spinach", "lettuce", "herb"}, "green_onion": {"green_onion", "onion", "leek"}}
KINDS = ("한국만", "해외만", "함께", "해외 먼저", "비슷한 나라", "품목별 나라")
THREADS = int(os.environ.get("LGB_THREADS", 4))


TABLE = "table14.parquet"


def data(h: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    f = pd.read_parquet(OUT / TABLE)
    f["grp"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])
    f["vv"] = f.vol.clip(0.005, 0.5)
    s = f[f"s{h}"].fillna(f.vv * np.sqrt(H[h] + 2) * 0.8).clip(0.01, 1.0)
    f["s"] = s
    X = pd.DataFrame({c: f[c] / s for c in MOVE})
    for c in ("U", "S", "L"):
        X[c] = f[f"{c}{h}"] / s
    X["volr"], X["range"], X["lvol"], X["ls"] = f.volr, f.range - 0.5, np.log(f.vv), np.log(s)
    X = X.clip(-6, 6)
    g = f.grp
    for n, k in (("store", STORE), ("meat", MEAT)):
        X[n] = g.isin(k).astype(float)
    Z = X.fillna(0).to_numpy()
    U, st = X.U.fillna(0).to_numpy()[:, None], X[["store", "meat"]].to_numpy()
    Z = np.column_stack([np.ones(len(X)), Z, X[["U", "norm", "c48"]].isna().to_numpy(float), U * st, X.norm.fillna(0).to_numpy()[:, None] * st, X.m13.fillna(0).to_numpy()[:, None] * st])
    f["y"] = f[f"y{h}"]
    f["known"] = f.t + H[h] + 3 + f.lag
    return f, X.to_numpy(np.float32), Z


def similar(upto: int = 2019 * 48) -> pd.Series:
    """나라·품목 줄의 성격(계절 폭, 변동성, 되돌림, 급변 빈도)과 한국 같은 부류의 거리. 2018년까지의 값만."""
    f = pd.read_parquet(OUT / "table14.parquet", columns=["country", "item", "t", "c1", "c4", "y1", "U1", "vol", "norm"])
    f = f[f.t < upto]
    f["grp"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])

    def sig(g):
        v = g.c4.dropna()
        return pd.Series({"vol": np.log(g.vol.median() + 1e-4), "sea": g.U1.std() / (g.y1.std() + 1e-4), "rev": g[["norm", "y1"]].corr().iloc[0, 1], "mom": g[["c4", "y1"]].corr().iloc[0, 1], "jump": (v.abs() > 0.2).mean(), "n": len(g)})
    q = f.groupby(["country", "grp"]).apply(sig, include_groups=False)
    q = q[q.n >= 150].drop(columns="n").fillna(0)
    z = (q - q.mean()) / q.std()
    kr = z.loc["KR"]
    out = {}
    for (c, i), r in z.iterrows():
        if c != "KR":
            ref = kr.loc[i] if i in kr.index else kr.mean()
            out[(c, i)] = float(np.sqrt(((r - ref) ** 2).mean()))
    return pd.Series(out).rename_axis(["country", "grp"])


def weights(f: pd.DataFrame, m: np.ndarray, w: float, home: str = "KR") -> np.ndarray:
    """한국 줄 1, 해외 줄은 나라마다 같은 몫으로 나누되 합이 한국의 w배."""
    v = np.zeros(len(f))
    kr = (f.country == home).to_numpy()
    v[m & kr] = 1.0
    k = m & ~kr
    if k.any():
        n = f.country[k].value_counts()
        share = np.sqrt(n) / np.sqrt(n).sum()
        tot = w * max((m & kr).sum(), 1) if (m & kr).any() else k.sum()
        v[k] = f.country[k].map(share * tot / n).to_numpy()
    return v


def ridge(Z, y, v, lam, prior=None):
    P = np.eye(Z.shape[1]) * lam
    P[0, 0] = 1e-6
    b0 = np.zeros(Z.shape[1]) if prior is None else prior
    k = v > 0
    Zw = Z[k] * v[k][:, None]
    return np.linalg.solve(Zw.T @ Z[k] + P, Zw.T @ y[k] + P @ b0)


PAR = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_child_samples=200, colsample_bytree=0.6, subsample=0.7, subsample_freq=1, reg_lambda=10.0, max_bin=127, verbose=-1, num_threads=4, random_state=14)


def tree(X, y, v, n=250, init=None, lr=None, seed=14):
    k = v > 0
    par = {**PAR, "num_threads": THREADS, "random_state": seed, **({"learning_rate": lr} if lr else {})}
    m = lgb.LGBMRegressor(n_estimators=n, **par).fit(X[k], y[k], sample_weight=v[k], init_score=None if init is None else init[k])
    return m


def run(h: int, years: range, cfg: dict, learners=("ridge", "tree"), kinds=KINDS, target: str = "KR", extra: bool = False) -> pd.DataFrame:
    f, X, Z = data(h)
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    ok = np.isfinite(y)
    sim = similar()
    d = pd.Series(list(zip(f.country, f.grp))).map(sim.to_dict()).to_numpy(float)
    kr, isT = (f.country == "KR").to_numpy(), (f.country == target).to_numpy()
    want = f.grp.to_numpy()
    res = []
    for yr in years:
        t0 = yr * 48
        a = ok & (f.known < t0).to_numpy()
        z = isT & (f.t >= t0).to_numpy() & (f.t < t0 + 48).to_numpy() & (f.t % 4 == 2).to_numpy()
        if not z.any():
            continue
        o = f.loc[z, ["country", "item", "grp", "t", "p", "s", "y"]].copy()
        sets = {"한국만": a & kr, "해외만": a & ~kr, "함께": a, "비슷한 나라": a & (kr | (d < cfg["sim"]))}
        for lr in learners:
            fit = {}
            for k in kinds:
                w, lam = cfg[f"w_{lr}"], cfg["lam"]
                if k in sets:
                    v = weights(f, sets[k], w)
                    if lr == "ridge":
                        fit[k] = ridge(Z, y, v, lam)
                        o[f"{lr}|{k}"] = Z[z] @ fit[k] * o.s
                    else:
                        fit[k] = tree(X, y, v)
                        o[f"{lr}|{k}"] = fit[k].predict(X[z]) * o.s
                        if k == "한국만" and extra:                           # 결합 효과와 자료 효과를 나누려는 대조: 난수만 바꾼 한국만 모델 셋의 평균
                            o["tree|한국만 셋"] = (o["tree|한국만"] + sum(tree(X, y, v, seed=q).predict(X[z]) for q in (15, 16)) * o.s) / 3
                elif k == "해외 먼저":
                    v = weights(f, a & kr, 1)
                    if lr == "ridge":
                        b0 = fit.get("해외만", None)
                        b = ridge(Z, y, v, cfg["prior"], b0)
                        o[f"{lr}|{k}"] = Z[z] @ b * o.s
                    else:
                        base = fit["해외만"].predict(X)
                        m = tree(X, y, v, n=cfg["fine"], init=base, lr=0.03)
                        o[f"{lr}|{k}"] = (base[z] + m.predict(X[z])) * o.s
                elif k == "품목별 나라":
                    pr = np.full(z.sum(), np.nan)
                    for g in pd.unique(want[z]):
                        near = NEAR.get(g, {g})
                        v = weights(f, a & (kr | np.isin(want, list(near))), w)
                        v = v * np.where(kr & (want != g), cfg["other"], 1.0)
                        i = want[z] == g
                        if lr == "ridge":
                            pr[i] = Z[z][i] @ ridge(Z, y, v, lam)
                        elif g in ("onion", "garlic", "apple", "pear", "beef", "pork"):
                            pr[i] = tree(X, y, v, n=150).predict(X[z][i])
                    o[f"{lr}|{k}"] = pr * o.s
        if extra:
            o["tree|전이 셋"] = o[["tree|함께", "tree|해외 먼저", "tree|비슷한 나라"]].mean(axis=1)
        res.append(o)
    return pd.concat(res, ignore_index=True)


def truth(o: pd.DataFrame, h: int) -> pd.DataFrame:
    """한국 공식 정답(63개 줄, 대표 줄 규칙)과 22일까지의 마지막 가격을 붙인다."""
    from common12 import view22

    if h in (1, 2, 3, 6, 12):
        q = view22(pd.read_parquet(W / "r13/frame13.parquet", columns=["key", "date", "now", f"y_m{h}"]))
        q["t"] = (q.date.dt.year * 48 + (q.date.dt.month - 1) * 4 + 2).astype(int)
        o = o.merge(q.rename(columns={"key": "item", f"y_m{h}": "actual"})[["item", "t", "now", "actual"]].astype({"item": str}), on=["item", "t"], how="inner")
    else:
        o = o.assign(now=o.p, actual=o.p + o.y)
    o["goal"] = (month_of(o.t) + h).astype(str)
    return o


def gapfix(o: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """마지막 하루 값과 칸 평균의 차이를 얼마나 따라갈지: 앞 해들의 한국 줄에서만 정한 비율 하나."""
    o = o.sort_values("t").reset_index(drop=True)
    g = (o.now - o.p).fillna(0)
    yr = o.t // 48
    for c in cols:
        b = np.zeros(len(o))
        for y in sorted(yr.unique()):
            a = (yr < y) & o.actual.notna() & o[c].notna() & (pd.PeriodIndex(o.goal, freq="M") < pd.Period(f"{y}-01", "M"))
            if a.sum() > 300:
                r = (o.actual - o.p - o[c])[a].clip(-0.5, 0.5)
                b[yr == y] = np.clip((g[a] * r).sum() / (g[a] ** 2).sum(), 0, 1)
            else:
                b[yr == y] = 0.5
        o[f"P|{c}"] = o.p + o[c] + b * g
    return o


def table(o: pd.DataFrame, per: tuple, h: int) -> pd.DataFrame:
    v = o[o.goal.between(*per) & o.actual.notna()]
    rows = []
    for c in [c for c in o if c.startswith("P|")] + ["now"]:
        e = pd.Series(ape(v[c], v.actual), v.index)
        six = {k: e[v["item"] == k].mean() for k in ("onion", "clove", "apple_rep", "pear_rep", "beef", "pork")}
        rows.append({"model": c.replace("P|", ""), "n": int(e.notna().sum()), "all63": e.mean(), "six": np.mean(list(six.values())), **six})
    return pd.DataFrame(rows)


def unseen(h: int = 1, targets=("IN", "MX", "ES", "IT", "FR", "NL", "HU", "LK", "KR")) -> None:
    """평가 E: 그 나라를 빼고 배운 모델이 그 나라의 앞날을 맞히는가. 두 해마다 다시 배운다."""
    from joblib import Parallel, delayed

    f, X, _ = data(h)
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    ok, known, t = np.isfinite(y), f.known.to_numpy(), f.t.to_numpy()

    def job(c, yr):
        me = (f.country == c).to_numpy()
        a, z = ok & (known < yr * 48), ok & me & (t >= yr * 48) & (t < (yr + 2) * 48) & (t % 4 == 2)
        if z.sum() < 20:
            return None
        o = f.loc[z, ["country", "item", "t", "p", "s", "y"]].copy()
        o["그대로"], o["계절"] = 0.0, f.loc[z, f"U{h}"].fillna(0)
        if (a & me).sum() > 500:
            o["자기 나라만"] = tree(X, y, weights(f, a & me, 1, c)).predict(X[z]) * o.s
            o["함께"] = tree(X, y, weights(f, a, 0.3, c)).predict(X[z]) * o.s
        o["다른 나라만"] = tree(X, y, weights(f, a & ~me, 1, "없음")).predict(X[z]) * o.s
        return o
    r = Parallel(n_jobs=4)(delayed(job)(c, yr) for c in targets for yr in range(2016, 2027, 2))
    d = pd.concat([x for x in r if x is not None])
    d.to_parquet(OUT / f"unseen14_{h}.parquet")
    m = ["그대로", "계절", "자기 나라만", "다른 나라만", "함께"]
    out = pd.DataFrame({k: pd.Series(ape(d.p + d[k], d.p + d.y), d.index).groupby(d.country).mean() for k in m}).assign(n=d.groupby("country").size())
    out.to_csv(OUT / f"unseen14_{h}.csv")
    print(out.round(2).to_string())


BASE = {"w_ridge": 1.0, "w_tree": 1.0, "lam": 100.0, "prior": 1000.0, "fine": 100, "sim": 1.0, "other": 0.3}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev", "head", "unseen", "similar"))
    ap.add_argument("--h", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "similar":
        s = similar()
        s.rename("거리").reset_index().to_csv(OUT / "similar14.csv", index=False)
        print(s.sort_values().head(40), s.groupby("country").mean().sort_values())
    if a.cmd == "dev":
        rows = []
        for tag, cfg in {"기본": {}, "w0.3": {"w_ridge": 0.3, "w_tree": 0.3}, "w3": {"w_ridge": 3.0, "w_tree": 3.0}, "좁게": {"sim": 0.75, "prior": 300.0, "other": 0.1, "fine": 200}, "넓게": {"sim": 1.4, "prior": 5000.0, "other": 1.0, "fine": 50}, "lam30": {"lam": 1000.0}}.items():
            ln = ("ridge",) if tag == "lam30" else ("ridge", "tree")
            o = run(a.h, range(2014, 2022), {**BASE, **cfg}, ln)
            o = gapfix(truth(o, a.h), [c for c in o if "|" in c])
            r = table(o, A, a.h).assign(cfg=tag)
            for x in r.itertuples():
                log("H1 전이", f"h{a.h} {tag} {x.model}", "A", "MAPE63", x.all63)
            rows.append(r)
            print(r.round(3).to_string(), flush=True)
        pd.concat(rows).to_csv(OUT / f"tr_dev_{a.h}.csv", index=False)
    if a.cmd == "unseen":
        unseen(a.h)
    if a.cmd == "head":
        cfg = json.load(open(FZ))["transfer"]
        o = run(a.h, range(2014, 2027), {**BASE, **cfg}, extra=True)
        o = gapfix(truth(o, a.h), [c for c in o if "|" in c])
        o.to_parquet(OUT / f"tr_{a.h}.parquet")
        print(table(o, C, a.h).round(3).to_string())
