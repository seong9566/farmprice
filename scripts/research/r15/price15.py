"""H2. 예측한 물량을 가격 식에 넣으면 오차가 주는가(돼지·한우). -> price15_pred.parquet, price15.csv

    python price15.py dev | head

같은 릿지 식에서 물량 칸만 바꾼다.
  없음      : 가격의 과거만
  달력      : 목표 달의 영업일·명절 날수가 평년과 얼마나 다른지
  예측 물량 : herd15가 그날 낸 도축 전망이 평년(지난 3년 같은 달)보다 얼마나 많은지 + 달력
  실제 물량 : 나중에 나온 도축을 안다고 침(정보의 값. 성능에 넣지 않음)
정답과 지금 가격은 12·14차와 같은 줄이다.
"""

from __future__ import annotations

import glob
import json
import sys

import numpy as np
import pandas as pd
from common15 import (
    DEV,
    DEV1,
    DEV2,
    HEAD,
    HERE,
    OUT,
    RAW,
    D,
    P,
    W,
    ape,
    holm,
    judge,
    log,
    origin,
    state,
    without_top2,
)
from herd15 import CFG, HALF, PICK, calx, slaughter
from herd15 import run as herd_run

HP = (1, 2, 3, 6, 9, 12)
KINDS = ("없음", "달력", "예측 물량", "실제 물량")


def month_price(i: str) -> pd.Series:
    """2005년부터의 월평균 경락가(로그). 정답이 있는 달은 정답 값으로 바꿔 정의를 맞춘다."""
    j = [json.loads(x) for p in sorted(glob.glob(str(RAW / f"ekape_auction_month/{i}/*.jsonl"))) for x in open(p, encoding="utf8")]
    d = pd.DataFrame(j)
    d["m"] = pd.PeriodIndex(d.reqStartYmd.str[:6], freq="M")
    a = truth(i)
    best, s = 9, None
    col = [c for c in d if c.endswith("TotAmt") or c == "CTotAmt"]
    key = [c for c in ("cond", "gradeNm", "gradeCd", "sexCd", "sexNm") if c in d]
    for k, g in d.groupby(key, dropna=False):
        for c in col:
            x = np.log(pd.to_numeric(g.drop_duplicates("m").set_index("m")[c], errors="coerce")).replace(-np.inf, np.nan).dropna()
            z = (x - a).dropna()
            if len(z) > 100 and z.abs().mean() < best:
                best, s = z.abs().mean(), x
    s = s.sort_index().asfreq("M")
    old = s[: a.index[0] - 1] + (a - s).dropna().iloc[:24].mean()
    return pd.concat([old, a]).asfreq("M").interpolate(limit=2)


def truth(i: str) -> pd.Series:
    d = pd.read_parquet(W / "r14/final14_NM.parquet")
    d = d[(d["item"].astype(str) == i) & d.actual.notna()].drop_duplicates("goal")
    return pd.Series(d.actual.to_numpy(), pd.PeriodIndex(d.goal.astype(str), freq="M")).sort_index().asfreq("M")


def now(i: str) -> pd.DataFrame:
    """기준일(22일까지)의 마지막 값과 그달 1~22일 평균, 앞 7일 평균. 일별 자료가 없는 옛 달은 월평균으로 대신한다."""
    s = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    s = s[s.key.astype(str) == i].set_index("date").x.sort_index()
    out = {}
    for m, g in s.groupby(s.index.to_period("M")):
        q = g[g.index <= origin(m)]
        if len(q) >= 5:
            out[m] = (q.iloc[-1], q.mean(), q.iloc[-5:].mean())
    return pd.DataFrame(out, index=["last", "mtd", "wk"]).T


def base(i: str) -> pd.DataFrame:
    """가격 쪽 특징. 색인은 (기준 달 o, 앞선 달 h)."""
    x, n = month_price(i), now(i)
    rows = []
    for o in pd.period_range("2009-01", x.index[-1] + 1, freq="M"):
        mt = n.mtd.get(o, np.nan)
        wk = n.wk.get(o, np.nan)
        if not np.isfinite(mt):                                          # 일별이 없던 때: 그달 평균의 대신(학습에만 쓰임)
            mt = wk = x.get(o, np.nan)
        hist = x[: o - 1]
        cur = pd.concat([hist, pd.Series([mt], pd.PeriodIndex([o]))])
        if len(cur) < 49 or not np.isfinite(mt):
            continue
        for h in HP:
            g = o + h
            sea = [x.get(g - 12 * j, np.nan) - cur.get(o - 12 * j, np.nan) if g - 12 * j <= o - 1 else np.nan for j in range(1, 7)]
            sea = [v for v in sea if np.isfinite(v)][:5]
            nm = [cur.get(g - 12 * j, np.nan) - cur.loc[g - 12 * j - 11 : g - 12 * j].mean() for j in range(1, 7) if g - 12 * j <= o - 1][:4]
            rows.append({"o": o, "h": h, "g": g, "y": x.get(g, np.nan), "p0": wk, "sea": np.mean(sea), "sea1": sea[0], "gap12": cur.iloc[-12:].mean() - wk, "gap36": cur.iloc[-36:].mean() - wk, "m1": wk - cur.iloc[-2], "m3": wk - cur.iloc[-4], "yoy": wk - cur.iloc[-13], "norm": np.nanmean(nm)})
    return pd.DataFrame(rows)


def supply(i: str) -> pd.DataFrame:
    t = herd_run(i, start="2010-06" if i == "pork" else "2010-06", **CFG[PICK[i]])
    if i in HALF:
        t["m"] = (t.m + t.naive_cal) / 2
    s = slaughter()[i]
    # 열두 달 뒤: 작년 같은 달(=기준 달)의 값이 아직 안 나왔으므로 그달 전망(h=0)을 바탕으로 쓴다
    zero = t[t.h == 0].set_index("o")
    q = t.h == 12
    t.loc[q, "m"] = [zero.m.get(r.o, np.nan) - zero.cal.get(r.o, np.nan) + r.cal for r in t[q].itertuples()]
    t["y"] = [s.get(g, np.nan) for g in t.g]
    known = lambda g, o: s.get(g, np.nan) if (g + 1).start_time + 19 * D <= origin(o) else np.nan
    nrm = [np.nanmean([known(r.g - 12 * j, r.o) for j in (1, 2, 3, 4)] or [np.nan]) for r in t.itertuples()]
    t["dev_pred"], t["dev_true"] = t.m - nrm, t.y - nrm
    cal = {}
    c = lambda m, o: cal.setdefault((m, o), calx(m, origin(o)))
    Z = np.array([c(r.g, r.o) - np.mean([c(r.g - 12 * j, r.o) for j in (1, 2, 3)], axis=0) for r in t.itertuples()])
    for k, n in enumerate(("wd", "sat", "ps", "as_", "pc", "ac")):
        t[f"c_{n}"] = Z[:, k]
    return t[["o", "h", "dev_pred", "dev_true", *[f"c_{n}" for n in ("wd", "sat", "ps", "as_", "pc", "ac")]]]


PF = ["sea", "sea1", "gap12", "gap36", "m1", "m3", "yoy", "norm"]
CF = ["c_wd", "c_ps", "c_as_", "c_pc", "c_ac"]


def fit(i: str, kind: str, t: pd.DataFrame, lam: float) -> pd.Series:
    F = PF + ([] if kind == "없음" else CF) + ({"예측 물량": ["dev_pred"], "실제 물량": ["dev_true"]}.get(kind, []))
    scale = {**{c: 0.1 for c in PF}, **{c: 0.25 for c in CF}, "c_wd": 0.07, "dev_pred": 0.05, "dev_true": 0.05}
    X = (t[F] / pd.Series(scale)[F]).fillna(0).clip(-4, 4).to_numpy()
    out = pd.Series(np.nan, t.index)
    for h in HP:
        q = np.flatnonzero((t.h == h).to_numpy())
        gi, oi = t.g.iloc[q].map(lambda m: m.ordinal).to_numpy(), t.o.iloc[q].map(lambda m: m.ordinal).to_numpy()
        y = (t.y - t.p0).iloc[q].to_numpy()
        for n, j in enumerate(q):
            if oi[n] < P("2013-01").ordinal:
                continue
            a = (gi < oi[n]) & np.isfinite(y)
            if a.sum() < 24:
                continue
            w = np.sqrt(0.5 ** ((oi[n] - oi[a]) / 72))
            A = np.column_stack([np.ones(a.sum()), X[q][a]]) * w[:, None]
            R = np.eye(A.shape[1]) * lam
            R[0, 0] = 0.01
            pr = np.zeros(A.shape[1])
            pr[1] = 0.1 * 0.7                                                # 시작점: 평년 계절의 7할
            b = np.linalg.solve(A.T @ A + R, A.T @ (np.clip(y[a], -0.6, 0.6) * w) + R @ pr)
            out.iloc[j] = t.p0.iloc[j] + np.r_[1, X[j]] @ b
    return out


def refs(i: str) -> pd.DataFrame:
    """기존 모델: 12차(다음 달·3·6개월), 14차 장기 모델(2·9·12개월은 '함께', 6개월의 해외 셋은 따로)."""
    z = []
    for h, n in ((1, "NM"), (3, "M3"), (6, "M6")):
        d = pd.read_parquet(W / f"r14/final14_{n}.parquet")
        d = d[d["item"].astype(str) == i]
        z.append(pd.DataFrame({"h": h, "g": pd.PeriodIndex(d.goal.astype(str), freq="M"), "r12": d.r12.to_numpy(), "r14": d.r14.to_numpy(), "T14": d.T14.to_numpy()}))
    for h in (2, 9, 12):                                                          # 장기 표의 사과·배는 대표 줄(정답과 같은 줄)을 읽는다
        d = pd.read_parquet(W / f"r14/long_{h}.parquet")
        d = d[d["item"].astype(str) == {"apple": "apple_rep", "pear": "pear_rep"}.get(i, i)]
        g = pd.PeriodIndex.from_ordinals(d.t.to_numpy() // 4 - 1970 * 12, freq="M") + h
        z.append(pd.DataFrame({"h": h, "g": g, "r12": d.p.to_numpy() + d["tree|함께"].to_numpy(), "r14": d.p.to_numpy() + d["tree|한국만"].to_numpy(), "T14": d.p.to_numpy() + d["tree|함께"].to_numpy()}))
    return pd.concat(z).drop_duplicates(["h", "g"])


def build(i: str, lam: float = 3.0) -> pd.DataFrame:
    t = base(i).merge(supply(i), on=["o", "h"], how="left")
    for k in KINDS:
        t[k] = fit(i, k, t, lam)
    t = t.merge(refs(i), on=["h", "g"], how="left")
    for k in KINDS:
        t[f"{k}+12차"] = (t[k] + t.r12) / 2
    t["셋"] = (t["예측 물량"] + t.r12 + t.T14) / 3
    return t.assign(item=i, goal=t.g.astype(str))


COLS = ["p0", "r12", "r14", "T14", *KINDS, *[f"{k}+12차" for k in KINDS], "셋"]


def tab(t, per):
    v = t[t.goal.between(*per) & t.y.notna()].dropna(subset=["r12", "예측 물량", "T14"])
    return v.groupby(["item", "h"]).apply(lambda q: pd.Series({"n": len(q), **{c: ape(q[c], q.y).mean() for c in COLS}}), include_groups=False)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    if sys.argv[1] == "dev":
        for lam in (1.0, 3.0, 10.0):
            T = pd.concat(Parallel(2)(delayed(build)(i, lam) for i in ("pork", "beef")))
            for n, p in (("앞 절반", DEV1), ("뒤 절반", DEV2)):
                r = tab(T, p)
                print(lam, n, "\n", r.round(2).to_string())
                for (i, h), x in r.iterrows():
                    for c in COLS:
                        log("H2 가격", f"{i} h{h} {c} lam{lam}", n, "MAPE", x[c])
    LAM = 10.0
    CAND = [c for c in COLS if c not in ("p0", "r12", "r14") and "실제" not in c]
    FZ = HERE / "frozen15.json"
    if sys.argv[1] == "freeze":                                          # 계획의 규칙: 두 절반 모두 12차보다 나쁘지 않고 전체 2% 넘게 나은 것 가운데 가장 나은 것
        T = pd.concat(Parallel(2)(delayed(build)(i, LAM) for i in ("pork", "beef")))
        a, b, z = tab(T, DEV1), tab(T, DEV2), tab(T, DEV)
        pick = {}
        for k in z.index:
            ok = [c for c in CAND if a.loc[k, c] <= a.loc[k, "r12"] and b.loc[k, c] <= b.loc[k, "r12"] and z.loc[k, c] < 0.98 * z.loc[k, "r12"]]
            pick[f"{k[0]}|{k[1]}"] = min(ok, key=lambda c: z.loc[k, c]) if ok else "r12"
        fr = json.loads(FZ.read_text())
        fr["price"] = {"lam": LAM, "pick": pick}
        FZ.write_text(json.dumps(fr, ensure_ascii=False, indent=1))
        print(pick)
    if sys.argv[1] == "head":
        pick = json.loads(FZ.read_text())["price"]["pick"]
        T = pd.concat(Parallel(2)(delayed(build)(i, LAM) for i in ("pork", "beef"))).reset_index(drop=True)
        T["고른 것"] = np.nan
        for k, c in pick.items():
            i, h = k.split("|")
            q = (T["item"] == i) & (T.h == int(h))
            T.loc[q, "고른 것"] = T.loc[q, c]
        T.drop(columns=["o", "g"]).to_parquet(OUT / "price15_pred.parquet")
        v = T[T.goal.between(*HEAD) & T.y.notna()].dropna(subset=["r12", "예측 물량", "T14"])
        rows = []
        for (i, h), q in v.groupby(["item", "h"]):
            B = 6 if h >= 3 else 1
            for kind, c, r in [("물량 효과", "예측 물량", "달력"), ("정보의 값", "실제 물량", "달력"), ("달력 효과", "달력", "없음"), ("12차와 비교", "예측 물량", "r12"), ("12차와 비교", "고른 것", "r12")]:
                rows.append({"item": i, "h": h, "비교": kind, "모델": c, "고른 식": pick[f"{i}|{h}"], **judge(q[c], q[r], q.y, q.goal, B), "drop2": without_top2(q[c], q[r], q.y, q.goal)})
        r = pd.DataFrame(rows)
        for kd in ("물량 효과", "12차와 비교"):
            m = r["비교"] == kd
            r.loc[m, "p_holm"] = holm(r.p[m])
        r["state"] = [state(x, x["p_holm"], x["drop2"]) if x["p_holm"] == x["p_holm"] else "참고" for x in r.to_dict("records")]
        r.to_csv(OUT / "price15.csv", index=False)
        print(r[["item", "h", "비교", "모델", "고른 식", "n", "ref", "cand", "gain_pct", "p", "p_holm", "drop2", "state"]].round(3).to_string())
        x = tab(T, HEAD)
        print(x.round(2).to_string())
        for (i, h), y in x.iterrows():
            for c in COLS:
                log("H2 가격", f"{i} h{h} {c} lam{LAM}", "평가", "MAPE", y[c])
