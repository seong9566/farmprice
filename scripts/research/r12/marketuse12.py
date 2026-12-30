"""가상 거래소의 검증과 쓰임.

    <numba 환경>/bin/python scripts/research/r12/marketuse12.py check       # market12_check.csv(장부 보존), market12_ten.csv(열 가지 현상의 부호 시험)
    <numba 환경>/bin/python scripts/research/r12/marketuse12.py forecast    # market12_fc.parquet, H6 -> market12_h6.csv
    <numba 환경>/bin/python scripts/research/r12/marketuse12.py ablate      # market12_ablate.csv(기능을 하나씩 껐을 때)
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from functools import lru_cache

import market12 as K
import numpy as np
import pandas as pd
from calib12 import BASE, feats
from common12 import HERE, OUT, W, ape, judge

PARAMS = {k: replace(BASE[k], **v["params"]) for k, v in json.load(open(HERE / "params12.json")).items()} if (HERE / "params12.json").exists() else BASE
KO = {"onion": "저장 작물(양파)", "pork": "매일 출하(돼지)"}


@lru_cache(maxsize=4096)
def warmed(item: str, seed: int, w: int = 0, p: K.Par | None = None):
    p = p or PARAMS[item]
    st, ws = K.warm(p, 10 + seed, 5)
    return (K.run(p, w, 50 + seed, 0, st, ws)["state"] if w else st), ws


K.Par.__hash__ = lambda self: hash(K.astuple(self))


def pair(item: str, seed: int, weeks: int, w0: int = 0, p: K.Par | None = None, base_kw: dict | None = None, **kw):
    """같은 난수로 충격이 없는 시장과 있는 시장을 함께 돌린다."""
    st, ws = warmed(item, seed, w0)
    p = p or PARAMS[item]
    a = K.run(PARAMS[item] if base_kw is None else base_kw.pop("p", p), weeks, 500 + seed, w0, st, ws, **(base_kw or {}))
    b = K.run(p, weeks, 500 + seed, w0, st, ws, **kw)
    return pd.DataFrame(a["out"], columns=K.COL), pd.DataFrame(b["out"], columns=K.COL)


def check(n: int = 40) -> None:
    rows, rng = [], np.random.default_rng(12)
    for item in PARAMS:
        for s in range(n):
            st, ws = warmed(item, s)
            wk = 520
            kw = {} if s % 2 == 0 else {"harvest": np.exp(0.3 * rng.normal(size=wk)), "demand": np.exp(0.2 * rng.normal(size=wk)), "cost": np.exp(0.3 * rng.normal(size=wk)), "impcap": rng.uniform(0, 3, wk), "gov": rng.choice([0, 0, 0, 0.3, -0.3], wk)}
            r = K.run(PARAMS[item], wk, 700 + s, 0, st, ws, **kw)
            o = r["out"]
            rows.append({"item": KO[item], "seed": s, "stress": s % 2 == 1, "weeks": wk, "goods_error": r["goods_error"], "money_error": r["money_error"], "min_stock": r["min_stock"], "min_cash": r["min_cash"], "traded_weeks_pct": (o[:, 1] > 1e-6).mean() * 100, "unfilled_ask_pct": o[:, 4].sum() / o[:, 2].sum() * 100, "unfilled_bid_pct": o[:, 5].sum() / o[:, 3].sum() * 100, "consumer_short_pct": o[:, 8].sum() / (o[:, 8] + o[:, 9]).sum() * 100, "waste_pct": o[:, 22].sum() / o[:, 9].sum() * 100, "bankrupt": o[:, 23].sum(), "price_mean": o[:, 0].mean(), "price_min": o[:, 0].min(), "price_max": o[:, 0].max()})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "market12_check.csv", index=False)
    print(d.groupby(["item", "stress"])[["goods_error", "money_error", "min_stock", "min_cash", "traded_weeks_pct", "unfilled_ask_pct", "unfilled_bid_pct", "consumer_short_pct", "waste_pct", "bankrupt", "price_mean"]].agg("mean").round(4).T.to_string())
    ten(n)


def ten(n: int) -> None:
    rows = []
    lg = np.log
    for item in PARAMS:
        w0 = 18 if item == "onion" else 0                                                # 저장 작물은 수확 직전에서 시작
        N, R = 78, {}
        for s in range(n):
            h = np.ones(N)
            cut, glut, dip = h.copy(), h.copy(), h.copy()
            cut[2:54], glut[2:54], dip[2:10 if item == "onion" else 8] = 0.75, 1.20, 0.6
            a, b = pair(item, s, N, w0, harvest=cut)
            _, c = pair(item, s, N, w0, harvest=glut)
            m = lambda x, k=4: x.rolling(k).mean()
            r = R.setdefault
            r("1", []).append((a.volume > 1e-6).mean() - 0.95 if abs(lg(a.price).mean()) < 0.35 else -1)
            r("2", []).append(float((lg(m(b.price)) - lg(m(a.price)))[4:54].max()))
            r("3", []).append(float((lg(m(c.price)) - lg(m(a.price)))[4:54].min()))
            r("4", []).append(float((b.store_stock + b.farm_stock)[30:44].sum() / (b.farm_stock + b.store_stock)[10:16].sum() - (a.store_stock + a.farm_stock)[30:44].sum() / (a.farm_stock + a.store_stock)[10:16].sum()) if item == "onion" else float(b.farm_sell_rate[4:20].mean() - a.farm_sell_rate[4:20].mean()))
            r("5", []).append(float(lg(b.eaten[8:54].sum() / a.eaten[8:54].sum())))
            _, d = pair(item, s, N, w0, cost=np.r_[np.ones(2), np.full(N - 2, 0.7)], impcap=np.r_[np.ones(2), np.full(N - 2, 2.0)])
            r("6", []).append(float(lg(d.price[12:54].mean() / a.price[12:54].mean())))
            _, e = pair(item, s, 130, w0, harvest=np.r_[dip, np.ones(130 - N)])
            a2, _ = pair(item, s, 130, w0)
            g = (lg(m(e.price, 8)) - lg(m(a2.price, 8))).abs()
            r("7", []).append(float(g[104:].mean() - g[4:40].max() * 0.35))                       # 두 해 뒤 남은 차이가 가장 컸을 때의 35% 아래
            hi, lo = replace(PARAMS[item], herd=0.9), replace(PARAMS[item], herd=0.0)
            _, h1 = pair(item, s, N, w0, p=hi, harvest=cut)
            _, h0 = pair(item, s, N, w0, p=lo, harvest=cut)
            _, h1b = pair(item, s, N, w0, p=hi)
            _, h0b = pair(item, s, N, w0, p=lo)
            r("8", []).append(float((lg(h1.price) - lg(h1b.price)).abs().max() - (lg(h0.price) - lg(h0b.price)).abs().max()))
            gv = np.zeros(N)
            gv[6:26] = 0.15
            _, q = pair(item, s, N, w0, harvest=cut, gov=gv)
            r("9", []).append(float(lg(q.price[7:30].mean() / b.price[7:30].mean())))
            up, dn = np.ones(N), np.ones(N)
            up[2:54], dn[2:54] = 0.85, 1.15
            _, u = pair(item, s, N, w0, harvest=up)
            _, v = pair(item, s, N, w0, harvest=dn)
            pu, pv = lg(u.price[6:20].mean() / a.price[6:20].mean()), lg(a.price[6:20].mean() / v.price[6:20].mean())
            ru, rv = lg(u.retail_price[6:20].mean() / a.retail_price[6:20].mean()), lg(a.retail_price[6:20].mean() / v.retail_price[6:20].mean())
            r("10", []).append(float(ru / max(pu, 0.02) - rv / max(pv, 0.02)))
        name = {"1": ("평상시 가격 형성", ">=0", "충격 없이 값이 평년 둘레에 있고 95% 넘는 주에 거래가 이뤄진다"), "2": ("공급 부족 급등", ">0.18", "출하 -25%에서 넉 주 평균 가격이 가장 많이 오른 폭(로그)"), "3": ("과잉생산 폭락", "<-0.12", "출하 +20%에서 가장 많이 내린 폭(로그)"), "4": ("오를 때 출하 지연", ">0" if item == "onion" else "<0", "부족할 때 재고를 더 늦게까지 들고 있음(양파) / 농가 출하율이 낮아짐(돼지)"), "5": ("값이 오른 뒤 소비 감소", "<0", "부족할 때 소비량 변화(로그)"), "6": ("수입 확대로 값 내림", "<0", "수입 원가 -30%, 추가 한도 두 배일 때 값 변화(로그)"), "7": ("충격 뒤 회복", "<0", "여섯 주 충격 뒤 두 해째 남은 차이 - 가장 컸던 차이의 35%"), "8": ("군집이 흔들림을 키움", ">0", "군집 0.9와 0일 때 충격 크기의 차이(로그)"), "9": ("정부 방출로 값 내림", "<0", "부족할 때 비축을 풀면 값 변화(로그)"), "10": ("오름이 내림보다 빨리 소매로 번짐", ">0", "도매 변화가 소매로 옮겨 간 비율의 차이")}
        for k, v in R.items():
            nm, rule, how = name[k]
            v = np.array(v)
            ok = v >= 0 if rule == ">=0" else v > float(rule[1:]) if rule[0] == ">" else v < float(rule[1:])
            rows.append({"no": int(k), "phenomenon": nm, "item": KO[item], "measure": how, "rule": rule, "mean": v.mean(), "p10": np.quantile(v, 0.1), "p90": np.quantile(v, 0.9), "seeds_ok_pct": ok.mean() * 100, "pass": bool(ok.mean() >= 0.8)})
    d = pd.DataFrame(rows).sort_values(["no", "item"])
    d.to_csv(OUT / "market12_ten.csv", index=False)
    print(d.drop(columns="measure").round(3).to_string())


def start(item: str, seed: int, w0: int, dev: np.ndarray, stock_mul: float) -> tuple[K.State, np.ndarray]:
    """기준일의 관측으로 처음 상태를 맞춘다. dev: 지난 아홉 주의 '평년 대비 로그 가격', stock_mul: 재고의 평년 대비."""
    st, ws = warmed(item, seed, w0)
    st = st.copy()
    n = st.norm[(w0 - 1) % 52]
    st.prev[:] = np.exp(n + np.clip(dev, -1.2, 1.2))
    st.stock[: K.W0] *= stock_mul
    return st, ws


def forecast(seeds: int = 12) -> None:
    s = pd.read_parquet(W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"])
    out = []
    for item in PARAMS:
        x = s[s.key == item].set_index("date").x.sort_index()
        x = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=10).rolling(7, min_periods=2).mean()
        nm = pd.concat([x.shift(364 * j) for j in range(1, 6)], axis=1).mean(axis=1)                 # 앞선 다섯 해 같은 때
        h = pd.read_parquet(W / f"r11/head_{item}.parquet").sort_values(["origin", "k"])
        h = h[h.goal.between("2014-01", "2026-11")]
        for o, g in h.groupby("origin"):
            wk = min(51, (o.dayofyear - 1) // 7)
            d = (x - nm).reindex(o - pd.to_timedelta(np.arange(8, -1, -1) * 7, "D")).ffill().bfill().fillna(0).to_numpy()
            r = g.iloc[0]
            z = lambda v: 0.0 if not np.isfinite(v) else float(np.clip(v, -0.6, 0.6))
            if item == "onion":
                mul = np.exp(z(r.stock_dev))
                hv = np.ones(34) * np.exp(z(r.q_new))                                                  # 다음 수확(월보 면적·단수 기준)
                hv[: max(0, (18 - wk) % 52)] = 1.0
                if 18 <= wk <= 30:
                    hv[: 30 - wk + 1] = np.exp(z(r.q_new))
                kw = {"harvest": hv, "impcap": np.exp(z(r.imp_dev))}
            else:
                mul = np.exp(z(r.stock_dev))
                hv = np.exp(np.r_[np.full(13, z(r.coh3)), np.full(21, z(r.coh6))])
                kw = {"harvest": hv, "cost": np.exp(-0.5 * z(r.imp_rec)), "impcap": np.exp(z(r.imp_rec))}
            mv = []
            for sd in range(seeds):
                st, ws = start(item, sd, wk, d, mul)
                p1 = K.run(PARAMS[item], 34, 800 + sd, wk, st, ws, **kw)["out"][:, 0]
                b0, _ = warmed(item, sd, wk)
                p0 = K.run(PARAMS[item], 34, 800 + sd, wk, b0, ws)["out"][:, 0]
                l1, l0 = np.log(p1), np.log(p0)
                base1, base0 = np.log(st.prev[-1]), np.log(b0.prev[-1])
                mv.append([(l1 - base1) - (l0 - base0)])
            mv = np.mean(mv, axis=0)[0]
            for q in g.itertuples():
                t = pd.Period(q.goal, "M")
                a, b = max(0, (t.start_time - o).days // 7), min(33, (t.end_time - o).days // 7)
                sea = nm.reindex(pd.date_range(t.start_time, t.end_time.normalize()))                  # 평년(지난 다섯 해)의 목표 달 - 지금
                sea = pd.concat([x.shift(364 * j) for j in range(1, 6)], axis=1).mean(axis=1) if False else sea
                past = [x.reindex(pd.date_range(t.start_time, t.end_time.normalize()) - pd.Timedelta(days=364 * j)).mean() - x.asof(o - pd.Timedelta(days=364 * j)) for j in range(1, 6)]
                out.append({"item": item, "origin": o, "on": q.on, "k": q.k, "goal": q.goal, "actual": q.actual, "A": q.A, "known": q.known, "now7": x.asof(o), "season": float(np.nanmean(past)), "sim": float(mv[a : b + 1].mean())})
    d = pd.DataFrame(out)
    d["mkt_raw"] = d.now7 + d.season + d.sim
    d["mkt12"] = np.nan
    for (i, k), g in d.groupby(["item", "k"]):                                                        # 계절과 시장 반응의 무게를 앞 해들로만 정한다(0~1 격자)
        for y in sorted(g.origin.dt.year.unique()):
            a, z = g[g.known < pd.Timestamp(y, 1, 1)], g[g.origin.dt.year == y]
            best, w = 1e9, (0.5, 0.5)
            if len(a) >= 24:
                for c in np.arange(0, 1.01, 0.25):
                    for b in np.arange(0, 1.01, 0.1):
                        e = ape(a.now7 + c * a.season + b * a.sim, a.actual).mean()
                        if e < best:
                            best, w = e, (c, b)
            d.loc[z.index, "mkt12"], d.loc[z.index, "w_season"], d.loc[z.index, "w_sim"] = z.now7 + w[0] * z.season + w[1] * z.sim, w[0], w[1]
    d["seas_only"] = d.now7 + 0.5 * d.season
    d.to_parquet(OUT / "market12_fc.parquet")
    h6()


def h6() -> None:
    from common12 import holm

    d = pd.read_parquet(OUT / "market12_fc.parquet")
    rows = []
    for (i, k), g in d[d.goal.between("2022-01", "2026-11") & (d.on <= 22)].groupby(["item", "k"]):
        for c in ("mkt12", "mkt_raw"):
            rows.append({"item": i, "k": k, "cand_name": c, "ref_name": "A", **judge(g[c], g.A, g.actual, g.goal, int(k) if k > 1 else 1), "season_only": ape(g.seas_only, g.actual).mean(), "now": ape(g.now7, g.actual).mean(), "avg_with_A": ape((g[c] + g.A) / 2, g.actual).mean(), "w_sim": g.w_sim.mean(), "sim_corr": float(np.corrcoef(g.sim, g.actual - g.now7 - g.season)[0, 1])})
    r = pd.DataFrame(rows)
    i = (r.cand_name == "mkt12") & (r.k <= 3)
    r.loc[i, "p_holm"] = holm(r.p[i])
    r.to_csv(OUT / "market12_h6.csv", index=False)
    print(r.round(3).T.to_string())


def ablate() -> None:
    """기능을 하나씩 껐을 때 실제 가격의 특징에서 얼마나 멀어지나."""
    from calib12 import evaluate, loss

    t = json.load(open(HERE / "moments12.json"))
    off = {"전체": {}, "군집 없음": {"herd": 0.0}, "추세 추종 없음": {"trend": 0.0}, "재고 신호 없음": {"signal": 0.0}, "정보 잡음 없음": {"noise": 0.0}, "배우지 않음": {"learn": 1.0}, "수입 없음": {"imp_base": 0.0, "imp_cap": 0.0}, "저장업체 없음": {"cap_s": 0.01}, "소매 흥정 상대 1곳": {"talk": 1}, "장 분위기 없음": {"mood": 0.0}, "정부 없음": {"gov_cap": 0.0}, "출하 시기 조절 없음": {"hold": 0.0}}
    rows = []
    for i, p in PARAMS.items():
        for n, kw in off.items():
            m = evaluate(i, replace(p, **kw), 8)
            rows.append({"item": KO[i], "off": n, "loss": loss(m, t[i]), **{k: m[k] for k in ("vol1", "vol4", "vol13", "ac1", "ac4", "kurt", "skew4", "sup", "mean", "short")}})
        rows.append({"item": KO[i], "off": "실제(2013~2021)", **{k: v for k, v in t[i].items() if k != "sup_n"}})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "market12_ablate.csv", index=False)
    print(d.round(3).to_string())


if __name__ == "__main__":
    {"check": check, "forecast": forecast, "ablate": ablate, "h6": h6}[sys.argv[1]]()
