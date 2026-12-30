"""가상 거래소(H8): 맞추기, 배우는 참여자와 배우지 않는 참여자 견줌, 행동 재현, 가격 예측, 충격 시험.

    P=<numba가 있는 파이썬>
    $P scripts/research/r13/agents13.py moments                 # moments13.json (2021년까지: 맞추기용, 2022년부터: 확인용)
    $P scripts/research/r13/agents13.py search onion 2 0        # 품목, 배우는 단계(0·1·2), 조각 번호 -> r13/calib_onion_2_0.csv
    $P scripts/research/r13/agents13.py pick                    # params13.json
    $P scripts/research/r13/agents13.py reproduce               # agent13_moments.csv, agent13_behav.csv(다음 주 출하 예측), agent13_learn.csv(배우는 과정)
    $P scripts/research/r13/agents13.py forecast                # agent13_price.csv
    $P scripts/research/r13/agents13.py shock                   # agent13_shock.csv
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import astuple, replace

import market13 as K
import numpy as np
import pandas as pd
from common13 import B, HERE, OUT, RAW, W, ape, holm, judge

# isort: split
from calib12 import BASE as B12  # common13이 r12 폴더를 길에 넣은 뒤에 부른다
from calib12 import SPACE as S12
from calib12 import SUP_ONION, feats

BASE = {k: K.Par(**{f: getattr(v, f) for f in v.__dataclass_fields__}) for k, v in B12.items()}
SPACE = {**S12, "urge": (0.005, 0.35), "anchor": (0.0, 0.6), "impr": (0.0, 3.0), "mrho": (0.0, 0.9)}
MODE = {0: "배우지 않음", 1: "전망 규칙의 무게만 배움(12차 방식)", 2: "태도까지 경험으로 배움(13차)"}
PRICE = ["vol1", "vol4", "vol13", "ac1", "ac4", "kurt", "skew4"]
ACT = ["q_sd", "q_ac1", "q_resp", "q_rev"]


def behave(p: np.ndarray, q: np.ndarray, wk: np.ndarray) -> dict:
    """주별 값과 출하량에서 뽑은 행동의 특징: 계절을 뺀 출하의 흔들림, 지속, 지난 4주 값 변화에 대한 다음 주 출하의 반응, 같은 주 출하와 값의 관계."""
    lq, x = np.log(np.maximum(q, 1e-6)), np.log(p)
    s = pd.Series(lq).groupby(wk).transform("mean").rolling(5, center=True, min_periods=1).mean().to_numpy()
    d = np.clip(lq - s, -1.5, 1.5)
    d = d - pd.Series(d).rolling(52, min_periods=20, center=True).mean().fillna(0).to_numpy()
    r4 = np.r_[np.full(4, np.nan), x[4:] - x[:-4]]
    m = np.isfinite(r4[:-1])
    X = np.column_stack([np.ones(m.sum()), d[:-1][m], np.clip(r4[:-1][m], -0.5, 0.5)])
    b = np.linalg.lstsq(X, d[1:][m], rcond=None)[0]
    dx = np.r_[np.nan, np.diff(x)]
    ok = np.isfinite(dx)
    return {"q_sd": float(d.std()), "q_ac1": float(np.corrcoef(d[1:], d[:-1])[0, 1]), "q_resp": float(b[2]), "q_rev": float(np.corrcoef(d[ok], dx[ok])[0, 1]), "_ar": float(b[1])}


def weekly(item: str) -> pd.DataFrame:
    s = pd.read_parquet(OUT / "series13.parquet")
    x = np.exp(s[s.key == item].set_index("date").x).resample("W").mean().interpolate(limit=3)
    if item == "onion":
        v = pd.read_parquet(W / "r9/volume9.parquet")
        q = v[v.key == "onion"].set_index("date").kg.resample("W").sum()
    else:
        from live12_model import wide

        w = wide(RAW / "ekape_auction_recent" / "pork", "pork")
        q = w["heads"].resample("W").sum()
    d = pd.DataFrame({"p": x, "q": q}).dropna()
    d = d[d.q > 0]
    d["wk"] = np.minimum(51, (d.index.dayofyear - 1) // 7)
    return d


def moments() -> None:
    old, out = json.load(open(HERE.parent / "r12/moments12.json")), {}
    for k in BASE:
        d = weekly(k)
        out[k] = {}
        s = pd.read_parquet(OUT / "series13.parquet")
        w = np.exp(s[s.key == k].set_index("date").x).resample("W").mean().interpolate(limit=3).dropna()
        for nm, a, b in (("dev", "2013", "2021"), ("head", "2022", "2026")):
            g = d[a:b]
            out[k][nm] = {**feats(w[a:b].to_numpy()), **behave(g.p.to_numpy(), g.q.to_numpy(), g.wk.to_numpy()), "weeks_q": len(g)}
        out[k]["dev"]["sup"] = old[k]["sup"] if k == "pork" else SUP_ONION
    json.dump(out, open(HERE / "moments13.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


def supply(item: str, p: K.Par, warmed: list, lrn: int, cut: float = 0.9) -> float:
    v = []
    for s, (st, ws) in enumerate(warmed):
        n = 64
        h = np.ones(n)
        a = K.run(p, n, 900 + s, 0, st, ws, harvest=h, lrn=lrn)["out"][:, 0]
        h[18 if item == "onion" else 4:] = cut
        b = K.run(p, n, 900 + s, 0, st, ws, harvest=h, lrn=lrn)["out"][:, 0]
        j = slice(26, 64) if item == "onion" else slice(8, 40)
        v.append(np.log(b[j].mean() / a[j].mean()))
    return float(np.mean(v) / np.log(cut))


def evaluate(item: str, p: K.Par, lrn: int, seeds: int = 2, off: int = 0) -> dict:
    f, warmed, bad = [], [], 0.0
    for s in range(off, off + seeds):
        st, ws = K.warm(p, 10 + s, 5, lrn)
        r = K.run(p, 52 * 9, 100 + s, 0, st, ws, lrn=lrn)
        o = r["out"]
        P = np.maximum(o[:, 0], 1e-3)
        bad += o[:, 8].mean() + float(P.min() < 0.1) + float(P.max() > 8)
        f.append({**feats(P), **behave(P, o[:, 1], np.arange(len(P)) % 52), "mean": float(np.log(P).mean()), "short": float(o[:, 8].mean())})
        warmed.append((st, ws))
    m = pd.DataFrame(f).mean().to_dict()
    m["sup"], m["bad"] = supply(item, p, warmed, lrn), bad / seeds
    return m


def parts(m: dict, t: dict) -> dict:
    """특징마다의 거리(0이면 똑같음, 1이면 두 배·절반이거나 상관 0.3 차이)."""
    lg = lambda k: abs(np.log(max(m[k], 1e-4) / t[k])) / np.log(2)
    d = {k: lg(k) for k in ("vol1", "vol4", "vol13", "kurt", "q_sd")}
    d |= {k: abs(m[k] - t[k]) / 0.3 for k in ("ac1", "ac4", "skew4", "q_ac1", "q_rev")}
    d["q_resp"] = abs(m["q_resp"] - t["q_resp"]) / 0.3
    if "sup" in t:
        d["sup"] = abs(np.log(max(-m["sup"], 0.05) / -t["sup"])) / np.log(2)
    return d


def loss(m: dict, t: dict) -> float:
    d = parts(m, t)
    w = {"vol1": 2, "vol4": 2, "vol13": 2, "sup": 3, "kurt": 0.3}
    return float(sum(w.get(k, 0.7) * min(v, 4) ** 2 for k, v in d.items()) + 15 * m["bad"] + 4 * max(0, abs(m["mean"]) - 0.25))


def search(item: str, lrn: int, part: int, secs: float = 75) -> None:
    rng, t = np.random.default_rng(1300 + 10 * part + lrn), json.load(open(HERE / "moments13.json"))[item]["dev"]
    rows, best, t0 = [], [], time.time()
    if part:                                                       # 둘째 조각부터는 앞 조각에서 좋았던 곳 둘레에서
        prev = pd.concat([pd.read_csv(f) for f in OUT.glob(f"calib_{item}_{lrn}_*.csv")]).nsmallest(15, "loss")
        best = [(r.loss, {k: float(r[k]) for k in SPACE}) for _, r in prev.iterrows()]
    while time.time() - t0 < secs:
        if not best or (not part and time.time() - t0 < secs / 2):
            c = {k: float(rng.uniform(a, b)) for k, (a, b) in SPACE.items()}
        else:
            z = best[rng.integers(len(best))][1]
            c = {k: float(np.clip(z[k] + 0.12 * (b - a) * rng.normal() if rng.random() < 0.6 else z[k], a, b)) for k, (a, b) in SPACE.items()}
        m = evaluate(item, replace(BASE[item], **c), lrn)
        v = loss(m, t)
        v = v if np.isfinite(v) else 1e6
        best = sorted([*best, (v, c)], key=lambda z: z[0])[:15]
        rows.append({"loss": v, **c})
    pd.DataFrame(rows).sort_values("loss").head(200).assign(tried=len(rows)).to_csv(OUT / f"calib_{item}_{lrn}_{part}.csv", index=False)
    print(item, lrn, part, len(rows), "번", round(best[0][0], 2))


def pick(item: str) -> None:
    t = json.load(open(HERE / "moments13.json"))[item]["dev"]
    out = {}
    for lrn in MODE:
        d = pd.concat([pd.read_csv(f) for f in OUT.glob(f"calib_{item}_{lrn}_*.csv")]).nsmallest(8, "loss")
        res = [(loss(evaluate(item, replace(BASE[item], **{k: float(r[k]) for k in SPACE}), lrn, 6, 20), t), {k: float(r[k]) for k in SPACE}) for _, r in d.iterrows()]
        v, c = min(res, key=lambda z: z[0])
        out[str(lrn)] = {"loss": v, "params": c}
        print(item, lrn, round(v, 2))
    json.dump(out, open(HERE / f"params13_{item}.json", "w"), ensure_ascii=False, indent=1)


def params(item: str, lrn: int) -> K.Par:
    return replace(BASE[item], **json.load(open(HERE / f"params13_{item}.json"))[str(lrn)]["params"])


def reproduce() -> None:
    from marketuse12 import PARAMS as P12

    T, rows, beh, lr = json.load(open(HERE / "moments13.json")), [], [], []
    for item in BASE:
        way = {MODE[k]: (params(item, k), k) for k in MODE}
        way["12차 거래소(그때 맞춘 값 그대로)"] = (K.Par(**{f: getattr(P12[item], f) for f in P12[item].__dataclass_fields__}), 1)
        coef = {}
        for nm, (p, l) in way.items():
            m = evaluate(item, p, l, 10, 40)
            coef[nm] = m
            for per in ("dev", "head"):
                d = parts(m, T[item][per])
                rows += [{"item": item, "way": nm, "period": per, "moment": k, "sim": m[k], "real": T[item][per][k], "distance": v} for k, v in d.items()]
        # 다음 주 출하(계절을 뺀 것)를 가상 시장 참여자의 반응 규칙으로 맞히기: 실제 자료의 반응 계수는 2021년까지만 쓴다
        d = weekly(item)
        x, lq = np.log(d.p), np.log(d.q)
        ly = pd.concat([lq.shift(52 * j).rolling(3, center=True, min_periods=1).mean() for j in (1, 2, 3)], axis=1).mean(axis=1)
        dev = (lq - ly)
        dev = dev - dev.shift(1).rolling(26, min_periods=8).mean()
        r4 = (x - x.shift(4)).clip(-0.5, 0.5)
        f = pd.DataFrame({"y": lq.shift(-1), "s": ly.shift(-1) + (lq - ly).shift(0).rolling(26, min_periods=8).mean(), "dev": dev, "r4": r4, "last": lq}).dropna()
        a, z = f[:"2021"], f["2022":]
        X = lambda q: np.column_stack([q.dev, q.r4])
        w = np.linalg.lstsq(X(a), a.y - a.s, rcond=None)[0]
        P = {"지난주 그대로": z["last"], "평년 계절": z.s, "지난주와 계절의 반반": (z["last"] + z.s) / 2, "실제 자료로 맞춘 반응식": z.s + X(z) @ w}
        for nm, m in coef.items():
            P[f"가상 참여자의 반응: {nm}"] = z.s + m["_ar"] * z.dev + m["q_resp"] * z.r4
        base = min(list(P)[:3], key=lambda c: ape(P[c], z.y).mean())
        g = pd.Series(z.index.strftime("%Y-%m"), z.index)
        beh += [{"item": item, "way": n, "base": base, **judge(v, P[base], z.y, g)} for n, v in P.items()]
        # 배우는 과정: 분기마다의 태도와 가격 특징
        for l in MODE:
            G = []
            for s in range(8):
                st = K.fresh(params(item, l))
                r = K.run(params(item, l), 52 * 20, 300 + s, 0, st, None, lrn=l)
                G.append(pd.DataFrame(r["out"], columns=K.COL).assign(year=np.arange(52 * 20) // 52, seed=s))
            G = pd.concat(G)
            G["lp"] = np.log(G.price)
            G["d1"] = G.groupby("seed").lp.diff().abs()
            v = G.groupby("year").agg(price=("price", "mean"), weekly_move=("d1", "mean"), short=("consumer_short", "mean"), hold=("g_hold", "mean"), trend=("g_trend", "mean"), buffer=("g_buffer", "mean"), store=("g_store", "mean"), waste=("waste", "mean"), bankrupt=("bankrupt", "sum")).reset_index()
            lr.append(v.assign(item=item, way=MODE[l]))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "agent13_moments.csv", index=False)
    pd.concat(lr).to_csv(OUT / "agent13_learn.csv", index=False)
    e = pd.DataFrame(beh)
    e.to_csv(OUT / "agent13_behav.csv", index=False)
    r["part"] = np.where(r.moment.str.startswith("q_"), "행동", np.where(r.moment == "sup", "공급 탄력성", "가격"))
    print(r.groupby(["item", "period", "part", "way"]).distance.mean().unstack().round(2).to_string())
    print(r[r.moment.isin(["sup", "vol1", "vol4", "vol13"]) & (r.period == "dev")].pivot_table(index=["item", "moment", "real"], columns="way", values="sim").round(3).to_string())
    print(e[["item", "way", "base", "n", "cand", "ref", "gain_pct", "p"]].round(3).to_string())


def forecast(seeds: int = 10) -> None:
    """12차와 같은 방법(기준일의 값·재고·수확 전망으로 시작 상태를 맞춤)으로 다음 달 가격을 낸다."""
    s = pd.read_parquet(OUT / "series13.parquet")
    out = []
    for item in BASE:
        x = s[s.key == item].set_index("date").x.sort_index()
        x = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=10).rolling(7, min_periods=2).mean()
        nm = pd.concat([x.shift(364 * j) for j in range(1, 6)], axis=1).mean(axis=1)
        h = pd.read_parquet(W / f"r11/head_{item}.parquet")
        h = h[h.goal.between("2015-01", "2026-11") & (h.k.isin([1, 3])) & (h.on <= 22)].sort_values(["origin", "k"])
        for l in MODE:
            p = params(item, l)
            W0 = {}
            for sd in range(seeds):
                st, ws = K.warm(p, 10 + sd, 5, l)
                c = st
                for w in range(52):
                    W0[sd, w] = (c, ws)
                    c = K.run(p, 1, 50 + sd, w, c, ws, lrn=l)["state"]
            for o, g in h.groupby("origin"):
                wk = min(51, (o.dayofyear - 1) // 7)
                d = (x - nm).reindex(o - pd.to_timedelta(np.arange(8, -1, -1) * 7, "D")).ffill().bfill().fillna(0).to_numpy()
                r = g.iloc[0]
                z = lambda v: 0.0 if not np.isfinite(v) else float(np.clip(v, -0.6, 0.6))
                if item == "onion":
                    hv = np.ones(20) * np.exp(z(r.q_new))
                    hv[: max(0, (18 - wk) % 52)] = 1.0
                    if 18 <= wk <= 30:
                        hv[: 30 - wk + 1] = np.exp(z(r.q_new))
                    kw = {"harvest": hv, "impcap": np.exp(z(r.imp_dev))}
                else:
                    kw = {"harvest": np.exp(np.r_[np.full(13, z(r.coh3)), np.full(7, z(r.coh6))]), "cost": np.exp(-0.5 * z(r.imp_rec)), "impcap": np.exp(z(r.imp_rec))}
                mv = []
                for sd in range(seeds):
                    b0, ws = W0[sd, wk]
                    st = b0.copy()
                    st.prev[:] = np.exp(st.norm[(wk - 1) % 52] + np.clip(d, -1.2, 1.2))
                    st.stock[: K.W0] *= np.exp(z(r.stock_dev))
                    l1 = np.log(K.run(p, 20, 800 + sd, wk, st, ws, lrn=l, **kw)["out"][:, 0]) - np.log(st.prev[-1])
                    l0 = np.log(K.run(p, 20, 800 + sd, wk, b0, ws, lrn=l)["out"][:, 0]) - np.log(b0.prev[-1])
                    mv.append(l1 - l0)
                mv = np.mean(mv, axis=0)
                for q in g.itertuples():
                    t = pd.Period(q.goal, "M")
                    a, b = max(0, (t.start_time - o).days // 7), min(19, (t.end_time - o).days // 7)
                    past = [x.reindex(pd.date_range(t.start_time, t.end_time.normalize()) - pd.Timedelta(days=364 * j)).mean() - x.asof(o - pd.Timedelta(days=364 * j)) for j in range(1, 6)]
                    out.append({"item": item, "way": MODE[l], "origin": o, "k": q.k, "goal": q.goal, "actual": q.actual, "A": q.A, "known": q.known, "now7": x.asof(o), "season": float(np.nanmean(past)), "sim": float(mv[a : b + 1].mean())})
    d = pd.DataFrame(out)
    d["cand"] = np.nan
    for _, g in d.groupby(["item", "way", "k"]):
        for y in sorted(g.origin.dt.year.unique()):
            a, z = g[g.known < pd.Timestamp(y, 1, 1)], g[g.origin.dt.year == y]
            best, w = 1e9, (0.5, 0.5)
            if len(a) >= 24:
                for c in np.arange(0, 1.01, 0.25):
                    for b in np.arange(0, 1.01, 0.1):
                        e = ape(a.now7 + c * a.season + b * a.sim, a.actual).mean()
                        if e < best:
                            best, w = e, (c, b)
            d.loc[z.index, "cand"], d.loc[z.index, "w_sim"] = z.now7 + w[0] * z.season + w[1] * z.sim, w[1]
    d.to_parquet(OUT / "agent13_price.parquet")
    rows = []
    for (i, w, k), g in d[d.goal.between(*B)].groupby(["item", "way", "k"]):
        rows.append({"item": i, "way": w, "k": k, **judge(g.cand, g.A, g.actual, g.goal, int(k) if k > 1 else 1), "season_only": ape(g.now7 + 0.5 * g.season, g.actual).mean(), "avg_with_A": ape((g.cand + g.A) / 2, g.actual).mean(), "w_sim": g.w_sim.mean(), "sim_corr": float(np.corrcoef(g.sim, g.actual - g.now7 - g.season)[0, 1])})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r.to_csv(OUT / "agent13_price.csv", index=False)
    print(r.drop(columns=["raw_decision", "ci_low", "ci_high"]).round(3).to_string())


def shock() -> None:
    """실제로 있었던 공급 충격과 크기 견주기. 실제 값은 12차 정리(생산량 변화와 뒤 6개월 값)와 11차 구제역 기록."""
    real = [("onion", "2012년 냉해(단수 -16%)", 0.84, 48.3), ("onion", "2019년산 과잉(생산 +20% 안팎)", 1.20, -30.0), ("pork", "2010~2011 구제역(사육 -33%)", 0.70, 61.0)]
    rows = []
    for item, nm, cut, act in real:
        for l in MODE:
            p, v = params(item, l), []
            for s in range(12):
                st, ws = K.warm(p, 60 + s, 5, l)
                h = np.ones(64)
                a = K.run(p, 64, 900 + s, 0, st, ws, harvest=h, lrn=l)["out"][:, 0]
                h[18 if item == "onion" else 4:] = cut
                b = K.run(p, 64, 900 + s, 0, st, ws, harvest=h, lrn=l)["out"][:, 0]
                j = slice(26, 52) if item == "onion" else slice(8, 34)
                v.append(b[j].mean() / a[j].mean() - 1)
            rows.append({"item": item, "event": nm, "way": MODE[l], "real_pct": act, "sim_pct": np.mean(v) * 100, "sim_low": np.quantile(v, 0.1) * 100, "sim_high": np.quantile(v, 0.9) * 100, "share_of_real": np.mean(v) * 100 / act})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "agent13_shock.csv", index=False)
    print(r.round(2).to_string())


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "search":
        search(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif c == "pick":
        pick(sys.argv[2])
    else:
        {"moments": moments, "reproduce": reproduce, "forecast": forecast, "shock": shock}[c]()
