"""가상 시장의 새 쓰임(부10). 13차 거래소(market13.py, 맞춘 값 그대로)로 충격을 견주고, 가짜 자료로 먼저 배우는 것이 도움이 되는지 본다.

    python world14.py scen       # world14_scen.csv: 충격 시나리오(공급, 수입 원가, 수입 한도, 수요, 비축)
    python world14.py replay     # world14_replay.csv: 실제 사건의 크기와 되돌아온 시간 대 가상 시장
    python world14.py synth      # world14_synth.csv: 가짜 시장 기록으로 먼저 배운 모델(63개 가격 다음 달), 실제 자료로만 채점
"""

import sys

import numpy as np
import pandas as pd
from common14 import A, C, OUT, W, ape, judge, log

ITEMS = {"onion": "양파", "pork": "돼지"}
NW = 104


def base(item: str, seeds: int):
    import agents13 as G
    import market13 as K
    p = G.params(item, 1)
    return p, [K.warm(p, 60 + s, 5, 1) for s in range(seeds)], K


def path(K, p, st, ws, s, **kw) -> np.ndarray:
    return K.run(p, NW, 900 + s, 0, st, ws, lrn=1, **kw)["out"]


def shape(d: np.ndarray, start: int) -> dict:
    """d: 주별 로그 가격 차이(충격 있음 - 없음). 꼭지, 꼭지까지 걸린 주, 절반으로 돌아온 주."""
    d = pd.Series(d).rolling(4, min_periods=1).mean().to_numpy()
    w = d[start:start + 60]
    k = int(np.abs(w).argmax())
    back = np.flatnonzero(np.abs(w[k:]) < abs(w[k]) / 2)
    return {"가장 큰 변화(%)": np.expm1(w[k]) * 100, "꼭지까지(주)": k, "절반으로 돌아오기까지(주)": k + int(back[0]) if len(back) else np.nan, "뒤 반년 평균(%)": np.expm1(w[:26].mean()) * 100}


def scen(seeds: int = 12) -> None:
    rows, paths = [], []
    for item, ko in ITEMS.items():
        p, warm, K = base(item, seeds)
        t0 = 18 if item == "onion" else 4
        n1 = lambda v, a=t0, b=NW: np.where((np.arange(NW) >= a) & (np.arange(NW) < b), v, 1.0)
        S = {"공급 10% 감소(한 해)": {"harvest": n1(0.9, t0, t0 + 52)}, "공급 20% 감소(한 해)": {"harvest": n1(0.8, t0, t0 + 52)}, "공급 20% 증가(한 해)": {"harvest": n1(1.2, t0, t0 + 52)}, "수입 원가 10% 오름(환율)": {"cost": n1(1.1)}, "수입 원가 20% 오름": {"cost": n1(1.2)}, "추가 수입 막힘": {"impcap": n1(0.0)}, "추가 수입 한도 두 배": {"impcap": n1(2.0)}, "수요 5% 증가": {"demand": n1(1.05)}, "명절 수요 4주 20%": {"demand": n1(1.2, t0 + 14, t0 + 18)}, "비축 방출(8주, 한 주 5%)": {"gov": np.where((np.arange(NW) >= t0) & (np.arange(NW) < t0 + 8), 0.05, 0.0)}, "공급 20% 감소 + 비축 방출": {"harvest": n1(0.8, t0, t0 + 52), "gov": np.where((np.arange(NW) >= t0 + 8) & (np.arange(NW) < t0 + 24), 0.05, 0.0)}, "공급 20% 감소 + 수입 한도 두 배": {"harvest": n1(0.8, t0, t0 + 52), "impcap": n1(2.0)}}
        b = [path(K, p, st, ws, s) for s, (st, ws) in enumerate(warm)]
        for nm, kw in S.items():
            D = np.array([np.log(path(K, p, st, ws, s, **kw)[:, 0] / b[s][:, 0]) for s, (st, ws) in enumerate(warm)])
            V = np.array([path(K, p, st, ws, s, **kw)[t0:t0 + 26, 1].mean() / b[s][t0:t0 + 26, 1].mean() - 1 for s, (st, ws) in enumerate(warm)])
            e = pd.DataFrame([shape(d, t0) for d in D])
            rows.append({"품목": ko, "충격": nm, **e.mean().to_dict(), "절반으로 돌아오기까지(주)": e["절반으로 돌아오기까지(주)"].fillna(61).median(), "60주 안에 못 돌아온 몫(%)": e["절반으로 돌아오기까지(주)"].isna().mean() * 100, "낮음(뒤 반년)": e["뒤 반년 평균(%)"].quantile(0.1), "높음(뒤 반년)": e["뒤 반년 평균(%)"].quantile(0.9), "거래량 변화(%)": V.mean() * 100})
            paths.append(pd.DataFrame({"품목": ko, "충격": nm, "주": np.arange(NW) - t0, "변화(%)": np.expm1(D.mean(0)) * 100}))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "world14_scen.csv", index=False)
    pd.concat(paths).to_csv(OUT / "world14_path.csv", index=False)
    print(r.round(1).to_string())


def replay(seeds: int = 10) -> None:
    """생산이 10% 넘게 바뀐 실제 해들: FAOSTAT 나라별 양파·돼지의 크기별 가격 반응과, 가상 시장에 같은 크기를 넣은 값."""
    f = pd.read_parquet(OUT / "flex14_rows.parquet")
    ev = pd.read_parquet(OUT / "events14.parquet")
    rows = []
    for item, ko in ITEMS.items():
        p, warm, K = base(item, seeds)
        t0 = 18 if item == "onion" else 4
        b = [path(K, p, st, ws, s) for s, (st, ws) in enumerate(warm)]
        x = f[f.품목 == item]
        for lo, hi, m in ((-0.35, -0.2, -0.26), (-0.2, -0.1, -0.14), (-0.1, -0.03, -0.06), (0.03, 0.1, 0.06), (0.1, 0.2, 0.14), (0.2, 0.35, 0.26)):
            z = x[x.dq.between(lo, hi)]
            h = np.where((np.arange(NW) >= t0) & (np.arange(NW) < t0 + 52), np.exp(m), 1.0)
            d = [np.log(path(K, p, st, ws, s, harvest=h)[t0:t0 + 52, 0].mean() / b[s][t0:t0 + 52, 0].mean()) for s, (st, ws) in enumerate(warm)]
            rows.append({"품목": ko, "생산 변화": f"{np.expm1(lo) * 100:.0f}~{np.expm1(hi) * 100:.0f}%", "실제 나라x해": len(z), "실제 가격(중앙 %)": np.expm1(z.dp.median()) * 100, "실제 25%": np.expm1(z.dp.quantile(0.25)) * 100, "실제 75%": np.expm1(z.dp.quantile(0.75)) * 100, "방향이 맞는 몫(%)": (np.sign(z.dp) == -np.sign(m)).mean() * 100, "가상 시장(%)": np.expm1(np.mean(d)) * 100})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "world14_replay.csv", index=False)
    print(r.round(1).to_string())
    e = ev[ev.종류.isin(["수출 금지", "수출 최저가", "수출 규제 완화", "수출길 막힘", "아프리카돼지열병", "구제역", "해외 수요 급증", "작황 부진", "수출세"]) & ev["계절뺀3"].notna()]
    t = e.groupby(["종류", "나라", "품목"]).agg(사건=("묶음", "nunique"), 한달=("계절뺀1", "mean"), 석달=("계절뺀3", "mean"), 반년=("계절뺀6", "mean"), 최대까지=("최대까지_칸", "median"), 정상화=("정상화_칸", "median")).reset_index()
    t.to_csv(OUT / "world14_events.csv", index=False)
    print(t.round(3).to_string())


def synth(runs: int = 60) -> None:
    import table14 as T
    import transfer14 as X
    from joblib import Parallel, delayed

    def make(item, s):
        import agents13 as G
        import market13 as K
        rng = np.random.default_rng(s)
        p = G.params(item, 1)
        st, ws = K.warm(p, 1000 + s, 5, 1)
        n = 52 * 12
        yr = np.repeat(rng.normal(0, 0.12, 12), 52)[:n]                       # 해마다 다른 작황
        r = K.run(p, n, 2000 + s, 0, st, ws, lrn=1, harvest=np.exp(yr), cost=np.exp(np.cumsum(rng.normal(0, 0.012, n)).clip(-0.4, 0.4)), demand=np.exp(np.cumsum(rng.normal(0, 0.004, n)).clip(-0.15, 0.15)))
        x = np.log(np.maximum(r["out"][:, 0], 0.05))
        t = np.floor(np.arange(n) * 48 / 52).astype(int)
        q = pd.Series(x).groupby(t).mean().to_numpy()
        f = T.one(q)
        f.insert(0, "t", 1980 * 48 + np.arange(len(q)))
        f.insert(0, "p", q)
        f.insert(0, "item", item)
        f.insert(0, "country", f"가짜{s}")
        return f.assign(lag=1)
    g = Parallel(n_jobs=3)(delayed(make)(i, s) for i in ITEMS for s in range(runs))
    real = pd.read_parquet(OUT / "table14.parquet")
    g = pd.concat(g, ignore_index=True)
    g["country"] = "SIM"
    pd.concat([real, g[real.columns]], ignore_index=True).to_parquet(OUT / "table14S.parquet")
    X.TABLE = "table14S.parquet"
    f, XX, _ = X.data(1)
    y = np.clip((f.y / f.s).to_numpy(), -4, 4)
    ok, kr, sim = np.isfinite(y), (f.country == "KR").to_numpy(), (f.country == "SIM").to_numpy()

    def job(yr):
        a = ok & (f.known < yr * 48).to_numpy()
        z = kr & (f.t // 48 == yr).to_numpy() & (f.t % 4 == 2).to_numpy()
        o = f.loc[z, ["country", "item", "grp", "t", "p", "s", "y"]].copy()
        t = lambda m, w: np.mean([X.tree(XX, y, X.weights(f, m, w), seed=s).predict(XX[z]) for s in (14, 15)], axis=0)
        o["sy|한국만"] = t(a & kr, 0) * o.s
        for w in (0.1, 0.3, 1.0):
            o[f"sy|한국+가짜 {w:g}"] = t(a & (kr | sim), w) * o.s
        o["sy|가짜만"] = t(ok & sim, 1) * o.s
        b = X.tree(XX, y, X.weights(f, ok & sim, 1)).predict(XX)
        m = X.tree(XX, y, X.weights(f, a & kr, 1), n=200, init=b, lr=0.04)
        o["sy|가짜로 먼저, 한국으로 이어"] = (b[z] + m.predict(XX[z])) * o.s
        return o
    o = pd.concat(Parallel(n_jobs=3)(delayed(job)(yr) for yr in range(2014, 2027)), ignore_index=True)
    o = X.gapfix(X.truth(o, 1), [c for c in o if c.startswith("sy|")])
    o.to_parquet(OUT / "world14_synth.parquet")
    d, h = X.table(o, A, 1), X.table(o, C, 1)
    for r in d.itertuples():
        log("부10 가짜 자료", r.model, "A", "MAPE63", r.all63)
    v = o[o.goal.between(*C) & o.actual.notna()].dropna(subset=[c for c in o if c.startswith("P|")])
    h["개발 MAPE"] = h.model.map(d.set_index("model").all63)
    h["준 몫(%)"] = [judge(v[f"P|{m}"], v["P|sy|한국만"], v.actual, v.goal)["gain_pct"] if m not in ("now", "sy|한국만") else 0 for m in h.model]
    h["p"] = [judge(v[f"P|{m}"], v["P|sy|한국만"], v.actual, v.goal)["p"] if m not in ("now", "sy|한국만") else np.nan for m in h.model]
    h.to_csv(OUT / "world14_synth.csv", index=False)
    (OUT / "table14S.parquet").unlink()
    print(h.round(3).to_string())


if __name__ == "__main__":
    {"scen": scen, "replay": replay, "synth": synth}[sys.argv[1]]()
