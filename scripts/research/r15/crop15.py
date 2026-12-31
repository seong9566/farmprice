"""농산물의 달별 도매시장 반입량(가락, 31개 품목, 2018~)을 0~12달 앞에서 예측한다. -> crop15_pred.parquet, crop15.csv

    python crop15.py dev | head

달력(장이 서는 날 수, 명절 위치)을 뺀 하루 반입량의 전년비를 최근 증감, 가격 전년비, 그해 생산량 전년비로 예측한다. 품목을 함께 배우고 품목마다의 차이는 줄여서 더한다.
"""

import sys

import numpy as np
import pandas as pd
from common15 import (
    HEAD,
    OUT,
    RAW,
    P,
    W,
    ape,
    calendar,
    holm,
    judge,
    log,
    origin,
    state,
    without_top2,
)

SIXV = {"onion": "onion", "clove": "clove", "apple": "apple_rep", "pear": "pear_rep"}
DEVC = ("2020-06", "2021-12")
F = ["sea", "yo1", "yo3", "yo6", "py1", "py3", "prod", "dcal", "dps", "das", "dpc", "dac"]


def volume() -> pd.DataFrame:
    v = pd.read_parquet(W / "r9/volume9.parquet")
    v["m"] = v.date.dt.to_period("M")
    v = v[v.m < P("2026-12")]
    g = v.groupby(["key", "m"]).kg.sum().unstack(0).asfreq("M")
    return np.log(g.where(g > 0))


def production() -> dict:
    """KOSIS 생산량(천 톤)의 전년비와 알게 되는 날. 양파·마늘은 그해 7월 25일, 사과·배는 12월 26일(그해 값), 그 전에는 전년 값."""
    k = pd.read_csv(RAW / "kosis_r9/kosis_crop_area_production.csv")
    out = {}
    for i, n, md in (("onion", "양파:생산량", "07-25"), ("clove", "마늘:생산량", "07-25"), ("apple", "사과:생산량", "12-26"), ("pear", "배:생산량", "12-26")):
        q = k[k["item"].str.replace(" ", "") == n]
        if q.empty:
            continue
        s = np.log(pd.to_numeric(q.drop_duplicates("period").set_index("period").value, errors="coerce"))
        s.index = s.index.astype(int)
        out[i] = (s - s.shift(1), md)
    return out


def prod_yoy(i, g, day, PR) -> float:
    """목표 달에 팔릴 물건의 생산 연도: 양파는 5월, 마늘은 6월, 사과·배는 9월부터 새 물건."""
    if i not in PR:
        return 0.0
    s, md = PR[i]
    y = g.year if g.month >= {"onion": 5, "clove": 6, "apple": 9, "pear": 9}[i] else g.year - 1
    return float(s.get(y, 0.0)) if pd.Timestamp(f"{y}-{md}") <= day else 0.0


def table() -> pd.DataFrame:
    V, PR = volume(), production()
    pr = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    pr["key"] = pr.key.astype(str)
    M = pr.assign(m=pr.date.dt.to_period("M")).groupby(["key", "m"]).x.mean().unstack(0)
    M = M.rename(columns={v: k for k, v in SIXV.items() if v != k}).loc[:, lambda d: ~d.columns.duplicated(keep="last")]
    cals = {}
    def c(m, day=None):
        if (m, day) not in cals:
            z = calendar(m, day)
            cals[(m, day)] = np.array([np.log(z["wd"] + z["sat"]), z["pre_seol"] / 20, z["post_seol"] / 15, z["pre_chus"] / 20, z["post_chus"] / 15])
        return cals[(m, day)]
    rows = []
    for i in V:
        s = V[i]
        price = M[i] if i in M else pd.Series(dtype=float)
        x = s - np.array([c(m)[0] for m in s.index])
        for o in pd.period_range("2019-04", s.index[-1] + 1, freq="M"):
            day, l = origin(o), o - 1
            yy = x - x.shift(12)
            py = price - price.shift(12)
            for h in range(13):
                g = o + h
                b = g - 12 if g - 12 <= l else None
                if b is None or not np.isfinite(s.get(b, np.nan)):
                    continue
                d = c(g, day) - c(b)
                sea = np.nanmean([x.get(g - 12 * j, np.nan) - x.get(l - 12 * j, np.nan) for j in (1, 2, 3)]) + x.get(l, np.nan) - x.get(b, np.nan)
                rows.append({"item": i, "o": str(o), "h": h, "g": str(g), "y": s.get(g, np.nan), "naive_ly": s[b], "naive_cal": s[b] + d[0], "sea": sea, "yo1": yy.get(l, np.nan), "yo3": yy.loc[l - 2 : l].mean(), "yo6": yy.loc[l - 5 : l].mean(), "py1": py.get(l, np.nan), "py3": py.loc[l - 2 : l].mean(), "prod": prod_yoy(i, g, day, PR) - 0, "dcal": 0.0, "dps": d[1], "das": d[2], "dpc": d[3], "dac": d[4]})
    return pd.DataFrame(rows)


def fit(t: pd.DataFrame, lam=30.0, own=100.0) -> pd.Series:
    sc = np.array([0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.15, 1, 0.3, 0.3, 0.3, 0.3])
    X = (t[F].fillna(0).to_numpy() / sc).clip(-3, 3)
    e = (t.y - t.naive_cal).clip(-0.8, 0.8).to_numpy()
    o, g = pd.PeriodIndex(t.o, freq="M"), pd.PeriodIndex(t.g, freq="M")
    oi, gi, it = np.array([p.ordinal for p in o]), np.array([p.ordinal for p in g]), pd.factorize(t["item"])[0]
    out = np.full(len(t), np.nan)
    hh = t.h.to_numpy()
    for u in np.unique(oi):
        if u < P("2020-04").ordinal:
            continue
        for h in range(13):
            z = (oi == u) & (hh == h)
            a = (np.abs(hh - h) <= 1) & (gi < u) & np.isfinite(e)                 # 이웃한 앞선 달을 함께 배움
            if a.sum() < 100 or not z.any():
                continue
            A, y = X[a], e[a]
            b = np.linalg.solve(A.T @ A + lam * np.eye(len(F)), A.T @ y)
            r = y - A @ b
            for j in np.flatnonzero(z):
                k = it[a] == it[j]
                b2 = np.linalg.solve(A[k].T @ A[k] + own * np.eye(len(F)), A[k].T @ r[k]) if k.sum() > 10 else 0
                out[j] = t.naive_cal.iloc[j] + X[j] @ (b + b2)
    return pd.Series(out, t.index)


def score(t, per) -> pd.DataFrame:
    v = t[t.g.between(*per) & t.y.notna() & t.m.notna()]
    rows = []
    for n, q in {"31개 품목": v, **{i: v[v["item"] == i] for i in SIXV}}.items():
        for h, z in q.groupby("h"):
            rows.append({"item": n, "h": h, "n": len(z), **{c: ape(z[c], z.y).mean() for c in ("m", "naive_ly", "naive_cal")}, "중앙 m": np.median(ape(z.m, z.y)), "중앙 작년": np.median(ape(z.naive_ly, z.y))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = table()
    if sys.argv[1] == "dev":
        for lam, own in ((30, 100), (100, 300), (300, 1000)):
            t["m"] = fit(t, lam, own)
            r = score(t, DEVC)
            r = r[r.h > 0].groupby("item")[["n", "m", "naive_ly", "naive_cal"]].mean()
            print(lam, own, "\n", r.round(2).to_string())
            for i, x in r.iterrows():
                log("A 반입량", f"{i} lam{lam}", "DEV", "MAPE h1~11", x.m)
    else:
        import json
        f = json.load(open("frozen15.json"))["crop"]
        t["m"] = fit(t, *f)
        t.to_parquet(OUT / "crop15_pred.parquet")
        r = score(t, HEAD)
        J = []
        for x in r.itertuples():
            q = t[t.g.between(*HEAD) & t.y.notna() & t.m.notna() & (t.h == x.h)]
            q = q if x.item == "31개 품목" else q[q["item"] == x.item]
            j = judge(q.m, q.naive_ly, q.y, q.g, 6 if x.h >= 3 else 1)
            J.append({"gain_pct": j["gain_pct"], "p": j["p"], "ci_high": j["ci_high"], "raw_decision": j["raw_decision"], "drop2": without_top2(q.m, q.naive_ly, q.y, q.g), "years_won": j["years_won"]})
        r = pd.concat([r, pd.DataFrame(J)], axis=1)
        r["p_holm"] = holm(r.p)
        r["state"] = [state(x, x["p_holm"], x["drop2"]) for x in r.to_dict("records")]
        r.to_csv(OUT / "crop15.csv", index=False)
        print(r.drop(columns=["ci_high", "raw_decision"]).round(2).to_string())
