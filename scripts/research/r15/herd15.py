"""H1. 돼지·한우 도축 마릿수를 0~12달 앞에서 예측한다. -> r15/herd15_pred.parquet, herd15.csv

    python herd15.py dev      # 2016~2021로 설정 고르기
    python herd15.py head     # 전 기간의 예측을 쓰고 2022~를 채점

생각: 도축 = (하루 도축 속도) × (그 달의 영업일). 속도는 계절, 최근 수준, 그리고 이미 태어나 있는 가축 수(월령별 사육)가 정한다.
1) 달력 효과 c(달): 전년 같은 달과의 차이를 평일·토요일·명절 앞뒤 날수의 차이로 설명하는 식. 앞 해들로만 맞춘다.
2) 달력을 뺀 값 x의 '작년 같은 달보다 얼마나'를 최근 증감과 코호트 증감으로 예측한다.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from common15 import (
    DEV,
    DEV1,
    DEV2,
    HEAD,
    OUT,
    RAW,
    D,
    P,
    ape,
    calendar,
    holm,
    judge,
    log,
    origin,
    state,
    without_top2,
)

HS = range(13)
CAL = ["lwd", "sat", "pre_seol", "post_seol", "pre_chus", "post_chus"]


def slaughter() -> pd.DataFrame:
    s = pd.read_csv(RAW / "kmta/slaughter.csv")
    s.index = pd.PeriodIndex(s.month.astype(str), freq="M")
    return np.log(s[["pork", "hanwoo"]].astype(float)).rename(columns={"hanwoo": "beef"}).asfreq("M")


def herd() -> dict[str, pd.DataFrame]:
    """분기 가축동향조사의 나이 묶음별 마릿수의 전년비(같은 표 안에서만 비교). 색인은 기준 달(3·6·9·12월), known은 다음 달 25일."""
    k = pd.read_csv(RAW / "kosis_r9/kosis_livestock_herd.csv")
    k["m"] = pd.PeriodIndex([f"{str(p)[:4]}-{int(str(p)[-1]) * 3:02d}" for p in k.period], freq="M")
    out = {}
    for i, (old, new, cut) in {"pork": ("DT_1EO096", "DT_1EO312", "2018-01"), "beef": ("DT_1EO093", "DT_1EO222", "2015-01")}.items():
        q = []
        for t in (old, new):
            g = k[k.tbl_id == t]
            c = g.c2.fillna("") + "|" + g["item"] if i == "beef" else g["item"]
            w = np.log(g.assign(c=c).pivot_table(index="m", columns="c", values="value").asfreq("M").astype(float))
            q.append((w - w.shift(12)).dropna(how="all"))
        y = pd.concat([q[0][q[0].index < P(cut)], q[1][q[1].index >= P(cut)]])
        y["known"] = [(m + 1).start_time + 24 * D for m in y.index]
        out[i] = y
    return out


def births() -> pd.Series:
    """한우 월별 출생(전국, 소 이력제)."""
    from common15 import RAW as R0
    z = []
    for f in sorted((R0 / "herd_age/beef").glob("births_*.csv")):
        b = pd.read_csv(f, header=None, encoding="utf-8-sig", dtype=str)
        r = b[b[0] == "전국"].iloc[0]
        for j in range(1, b.shape[1]):
            if b.iloc[1, j] == "한우" and b.iloc[2, j] == "전체":
                z.append((P(b.iloc[0, j].replace(". ", "-")), float(r[j].replace(",", ""))))
    s = pd.Series(dict(z)).sort_index()
    return np.log(s.asfreq("M"))


def cohort(i: str, h: dict, m0: pd.Period, g: pd.Period, day: pd.Timestamp) -> float:
    """목표 달 g에 도축될 가축이 마지막으로 알려진 조사에서 속해 있던 나이 묶음의 전년비."""
    q = h[i][h[i].known <= day]
    if q.empty:
        return np.nan
    r = q.iloc[-1]
    a = (g - q.index[-1]).n                                               # 조사부터 목표 달까지
    if i == "pork":                                                     # 출하 나이 약 6달
        w = {"4~6개월": (0, 1.5), "2~4개월": (2, 3.5), "2개월미만": (4, 5.5), "8개월이상:암컷": (8, 99)}
    else:                                                              # 거세 약 30달, 암소는 넓게
        w = {"합계|2세이상": (0, 4), "합계|1~2세": (8, 14), "합계|1세미만": (18, 99)}
    ks = list(w)
    pos = [sum(w[k]) / 2 if w[k][1] < 50 else w[k][0] for k in ks]
    return float(np.interp(a, pos, r[ks].astype(float).to_numpy()))


def calx(m: pd.Period, day=None) -> np.ndarray:
    c = calendar(m, day)
    return np.array([np.log(c["wd"]), c["sat"] / 4, c["pre_seol"] / 20, c["post_seol"] / 15, c["pre_chus"] / 20, c["post_chus"] / 15])


def ridge(X, y, lam, prior=None):
    b0 = np.zeros(X.shape[1]) if prior is None else prior
    return np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * lam, X.T @ y + lam * b0)


PRI = {"pork": np.array([1.0, 0.05, 0, 0, 0, 0]), "beef": np.array([1.0, 0.05, 0.5, -0.5, 0.5, -0.5])}


def run(i: str, use_cal=True, use_coh=True, lam=0.01, lam2=0.3, start="2013-01", scale=None) -> pd.DataFrame:
    s, H = slaughter()[i], herd()
    kn = pd.Series([(m + 1).start_time + 19 * D for m in s.index], s.index)
    X = np.vstack([calx(m) for m in s.index])
    B = births() if i == "beef" else None
    Bk = pd.Series([(m + 1).start_time + 19 * D for m in B.index], B.index) if i == "beef" else None
    rows = []
    for o in pd.period_range(P(start) - 36, s.index[-1] + 1, freq="M"):
        day = origin(o)
        ok = s[kn <= day]
        if len(ok) < 26:
            continue
        n = len(ok)
        if use_cal:
            dX, dy = X[12:n] - X[: n - 12], ok.to_numpy()[12:] - ok.to_numpy()[:-12]
            f = (np.abs(dy - np.median(dy)) < 0.35)                          # 구제역처럼 크게 튄 달은 달력 효과를 맞출 때 뺌
            b = ridge(dX[f], (dy - np.median(dy))[f], lam, PRI[i])
        else:
            b = np.zeros(X.shape[1])
        x = ok - X[:n] @ b
        l = ok.index[-1]
        yy = x - x.shift(12)
        for h in HS:
            g = o + h
            c = float(calx(g, day) @ b)
            sea = np.nanmean([x.get(g - 12 * j, np.nan) - x.loc[l - 12 * j - 2 : l - 12 * j].mean() for j in (1, 2, 3)])
            r = {"o": o, "h": h, "g": g, "y": s.get(g, np.nan), "gk": kn.get(g, pd.NaT), "cal": c, "last": x.iloc[-3:].mean(), "sea": sea, "ly": x.get(g - 12, np.nan), "ly2": x.get(g - 24, np.nan), "yo1": yy.iloc[-1], "yo3": yy.iloc[-3:].mean(), "yo12": yy.iloc[-12:].mean(), "raw_ly": ok.get(g - 12, np.nan), "raw_yo": (ok - ok.shift(12)).iloc[-3:].mean()}
            r["coh"] = cohort(i, H, l, g, day)
            q = B[Bk <= day] if i == "beef" else None
            r["birth"] = float(np.nanmean([q.get(g - a, np.nan) - q.get(g - a - 12, np.nan) for a in (29, 30, 31)])) if i == "beef" and (g - 43) in q.index else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    # 2단계: 작년 같은 달(달력 뺀 값)에서 얼마나 달라지나
    F = ["sea_", "yo1", "yo3", "yo12", "back"] + (["coh", "birth"] if use_coh else [])
    t["sea_"], t["back"] = t["last"] + t.sea - t.ly, t.ly2 - t.ly
    Z = t[F].clip(-0.3, 0.3).fillna(0).to_numpy() / 0.05
    prior = np.zeros(len(F))
    prior[0], prior[2] = 0.3 * 0.05, 0.3 * 0.05
    t["m"] = np.nan
    t["yx"] = np.nan
    for h in HS:
        i_h = np.flatnonzero(t.h == h)
        for j in i_h:
            r = t.iloc[j]
            if r.o < P(start):
                continue
            a = i_h[(t.gk.iloc[i_h] <= origin(r.o)).to_numpy() & t.y.iloc[i_h].notna().to_numpy() & t.ly.iloc[i_h].notna().to_numpy()]
            yt = np.clip((t.y - t.cal - t.ly).to_numpy()[a], -0.3, 0.3)
            w = 0.5 ** ((len(a) - 1 - np.arange(len(a))) / 60)
            Zw = Z[a] * np.sqrt(w)[:, None]
            b = ridge(Zw, yt * np.sqrt(w), lam2 * 100, prior) if len(a) >= 12 else prior
            t.iloc[j, t.columns.get_loc("m")] = r.cal + r.ly + Z[j] @ b
    t["naive_ly"], t["naive_yo"] = t.raw_ly, t.raw_ly + t.raw_yo
    t["naive_cal"] = [r.raw_ly + np.log(calendar(r.g, origin(r.o))["wd"] / calendar(r.g - 12)["wd"]) for r in t.itertuples()]
    return t.assign(item=i)


CFG = {"그대로(13차식)": dict(use_cal=False, use_coh=False), "달력": dict(use_coh=False), "달력+사육": {}, "사육만": dict(use_cal=False), "달력+사육 약하게": dict(lam2=1.0), "달력+사육 세게": dict(lam2=0.1)}


def krei(i="pork") -> pd.DataFrame:
    k = pd.read_csv(RAW / "krei_behavior/pork_outlook.csv")
    k = k[(k.variable == "slaughter") & (k.status == "outlook") & (k.target_from == k.target_to) & k.value_low.notna()]
    v = (k.value_low + k.value_high) / 2 * 1e4
    q = pd.DataFrame({"known": pd.to_datetime(k["pub"]) + D, "g": pd.PeriodIndex(k.target_from, freq="M"), "krei": np.log(v)})
    return q[(q.krei > np.log(9e5)) & (q.krei < np.log(2.2e6))]


def table(t: pd.DataFrame, per, cols) -> pd.DataFrame:
    v = t[t.g.between(P(per[0]), P(per[1])) & t.y.notna()].dropna(subset=cols)
    return v.groupby("h").apply(lambda q: pd.Series({c: ape(q[c], q.y).mean() for c in cols}), include_groups=False)


PICK = {"pork": "달력", "beef": "달력+사육"}                                 # 개발 기간(2016~2021) 1~12달 평균으로 고름
HALF = ("pork",)                                                         # 돼지는 '작년×영업일'과 반반이 개발에서 가장 나음(3.90 대 4.35, 4.18)


def head() -> None:
    from joblib import Parallel, delayed

    T = pd.concat(Parallel(2)(delayed(run)(i, **CFG[n]) for i, n in PICK.items()), ignore_index=True)
    k = T["item"].isin(HALF)
    T["m_alone"] = T.m
    T.loc[k, "m"] = (T.m + T.naive_cal)[k] / 2
    zero = T[T.h == 0].set_index(["item", "o"])                              # 열두 달 뒤: 바탕이 될 기준 달의 도축이 아직 안 나왔으므로 그달 전망을 바탕으로
    for c in ("m", "naive_ly", "naive_cal"):
        q = T.h == 12
        T.loc[q, c] = [zero[c].get((r.item, r.o), np.nan) - (zero.cal.get((r.item, r.o), np.nan) if c != "naive_ly" else 0) + (r.cal if c != "naive_ly" else 0) for r in T[q].itertuples()]
    T["o"], T["g"] = T.o.astype(str), T.g.astype(str)
    T.drop(columns="gk").to_parquet(OUT / "herd15_pred.parquet")
    T["goal"] = T.g
    rows = []
    for i, t in T.groupby("item"):
        v = t[t.goal.between(*HEAD) & t.y.notna()]
        for h, q in v.groupby("h"):
            for ref in ("naive_ly", "naive_cal"):
                j = judge(q.m, q[ref], q.y, q.goal, 6 if h >= 3 else 1)
                rows.append({"item": i, "h": h, "ref": ref, **j, "drop2": without_top2(q.m, q[ref], q.y, q.goal), "short_hit": np.nan})
            d = q.y - q.naive_ly
            p = q.m - q.naive_ly
            hit = (np.sign(p) == np.sign(d)).mean() * 100
            big = np.abs(d) >= np.log(1.05)
            rows[-1]["short_hit"], rows[-1]["big_hit"], rows[-1]["n_big"] = hit, (np.sign(p) == np.sign(d))[big].mean() * 100, int(big.sum())
    r = pd.DataFrame(rows)
    a = r.ref == "naive_ly"
    for m in (a, ~a):
        r.loc[m, "p_holm"] = holm(r.p[m])
    r["state"] = [state(x, x["p_holm"], x["drop2"]) for x in r.to_dict("records")]
    r.to_csv(OUT / "herd15.csv", index=False)
    print(r[["item", "h", "ref", "n", "cand", "ref", "gain_pct", "p_holm", "years_won", "drop2", "short_hit", "big_hit", "n_big", "state"]].round(2).to_string())
    k = krei()
    t = T[T["item"] == "pork"].assign(day=lambda x: [origin(P(o)) for o in x.o])
    m = []
    for x in t[t.goal.between("2016-01", "2026-11")].itertuples():
        q = k[(k.g == P(x.g)) & (k.known <= x.day)]
        if len(q):
            m.append((x.goal, x.h, x.y, x.m, x.naive_ly, x.naive_cal, q.krei.iloc[-1]))
    m = pd.DataFrame(m, columns=["goal", "h", "y", "R15", "작년 같은 달", "작년×영업일", "관측 월보"])
    m.to_csv(OUT / "herd15_krei.csv", index=False)
    m["per"] = np.where(m.goal < "2022", "2016~2021", "2022~2026")
    print(m[m.h <= 3].groupby(["per", "h"]).apply(lambda q: pd.Series({"n": len(q), **{c: ape(q[c], q.y).mean() for c in m.columns[3:7]}}), include_groups=False).round(2).to_string())


if __name__ == "__main__":
    from joblib import Parallel, delayed

    if sys.argv[1] == "head":
        head()
        sys.exit()
    ks = [(i, n) for i in ("pork", "beef") for n in CFG]
    res = dict(zip(ks, Parallel(4)(delayed(run)(i, **CFG[n]) for i, n in ks)))
    if sys.argv[1] == "dev":
        for i in ("pork", "beef"):
            r = {}
            for n in CFG:
                t = res[(i, n)]
                r[n] = table(t, DEV, ["m"]).m
                for p, q in (("DEV1", DEV1), ("DEV2", DEV2)):
                    log("H1 도축", f"{i} {n}", p, "MAPE(h1~12)", table(t, q, ["m"]).m.loc[1:].mean())
            r["작년 같은 달"], r["작년×영업일"] = (table(t, DEV, [c])[c] for c in ("naive_ly", "naive_cal"))
            print(i, "\n", pd.DataFrame(r).round(2).to_string(), "\n평균(1~12)", pd.DataFrame(r).loc[1:].mean().round(2).to_dict())
