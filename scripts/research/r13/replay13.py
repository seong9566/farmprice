"""과거 시장 재생 화면(HTML 한 파일). 이미 계산해 둔 결과만 싣는다. 화면에서 새로 만드는 숫자는 누적 평균뿐이다.

    python scripts/research/r13/replay13.py --out FARMPRICE_R13_MARKET_REPLAY.html
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from common13 import HERE, KO, OUT, SIX
from state13 import load

H = {"D1": 1, "D3": 3, "D7": 7, "D14": 14, "D30": 30}
EX = {"last": "마지막 값", "g8": "8차 전역 모델", "r9": "9차 전역 모델", "A": "10차 최종", "c10": "10차 결합", "g10": "10차 전역 모델", "o10": "10차 기존 품목 모델", "path12": "12차 경로 모델", "C11": "11차 물량 보정", "F11": "11차 수급 모델", "ridge13": "13차 릿지", "tree13": "13차 나무", "o_oper": "지금 운영 모델", "o_season_half": "계절 절반 규칙", "o_ridge": "7차 릿지", "o_lgbm": "7차 나무", "o_r4_stack": "4차 결합", "o_ma7": "7일 평균", "o_ma30": "30일 평균", "o_r2_ridge_heads": "2차 두수 릿지", "o_fm": "사전 학습 시계열 모델", "o_r7_stack": "7차 결합", "liv12": "12차 경매 모델"}
won = lambda s: [None if not np.isfinite(v) else round(float(np.exp(v)), 1 if np.exp(v) < 1000 else 0) for v in s]
num = lambda s, n=3: [None if v is None or v != v else round(float(v), n) for v in s]


def build() -> dict:
    s = pd.read_parquet(OUT / "series13.parquet", columns=["key", "date", "x"])
    band = pd.read_parquet(OUT / "band13.parquet")
    reg, brk = pd.read_parquet(OUT / "regime13.parquet"), pd.read_csv(OUT / "regime13_break.csv", parse_dates=["alarm"]).dropna(subset=["alarm"])
    mem = pd.read_parquet(OUT / "memory_d30.parquet", columns=["key", "date", "own", "own_near"])
    fail = pd.read_parquet(OUT / "failure13_D30.parquet")
    fin = {t: pd.read_parquet(OUT / f"final_{t}.parquet", columns=["item", "date", "now", "actual", "r13", "r12"]) for t in H}
    wt = pd.read_parquet(OUT / "weights_D30.parquet")
    sp = {h: pd.read_parquet(OUT / f"spike_{h}.parquet", columns=["key", "date", "p_in_up", "p_in_dn", "a50_in_up", "a50_in_dn", "cut"]) for h in (7, 30)}
    st = load()
    out = {}
    for i in SIX:
        x = s[(s.key == i) & (s.date >= "2021-10-25" if i == "pork" else (s.key == i) & (s.date >= "2021-06-01"))].set_index("date").x.sort_index()
        x = x[~x.index.duplicated()]
        d = x.index
        o = {"days": [str(t.date()) for t in d], "price": won(x)}
        for t in H:
            f = fin[t][fin[t]["item"] == i].assign(date=lambda q: pd.to_datetime(q.date)).set_index("date")
            f = f[~f.index.duplicated()].reindex(d)
            f.loc[(x - f.now).abs() > 0.005, ["r13", "r12", "actual", "now"]] = np.nan   # 표의 값과 화면의 값이 다른 정의인 날은 비운다
            b = band[(band["item"] == i) & (band.target == t)].set_index("date")
            b = b[~b.index.duplicated()].reindex(d)
            o[t] = {"r13": won(f.r13), "r12": won(f.r12), "act": won(f.actual), "lo": won(b.lo.where(f.r13.notna())), "hi": won(b.hi.where(f.r13.notna()))}
            for a in ("r13", "r12"):
                o[t][f"e_{a}"] = num(np.abs(np.expm1(f[a] - f.actual)) * 100, 2)
            o[t]["e_now"] = num(np.abs(np.expm1(f.now - f.actual)) * 100, 2)
        r = reg[reg["item"] == i].set_index("date")
        o["state"] = num(r.state[~r.index.duplicated()].reindex(d).ffill(limit=10), 0)
        for h in sp:
            q = sp[h][sp[h].key == i].set_index("date")
            q = q[~q.index.duplicated()].reindex(d)
            o[f"up{h}"], o[f"dn{h}"], o[f"aup{h}"], o[f"adn{h}"] = num(q.p_in_up), num(q.p_in_dn), num(q.a50_in_up, 0), num(q.a50_in_dn, 0)
            o["cut"] = round(float(np.expm1(q.cut.dropna().iloc[-1]) * 100), 0) if q.cut.notna().any() else None
        m = mem[mem.key == i].set_index("date")
        m = m[~m.index.duplicated()].reindex(d)
        o["near"] = [[[k.split("@")[1], round(float(np.expm1(float(k.split("@")[2])) * 100), 1)] for k in v.split("|")] if isinstance(v, str) else None for v in m.own_near]
        o["alarms"] = [str(t.date()) for t in brk[(brk["item"] == i) & (brk.alarm >= d[0])].alarm]
        g = fail[(fail["item"] == i) & fail.big & (fail.date >= d[0])]
        o["fails"] = [[str(t.date()), str((t + pd.Timedelta(days=30)).date()), round(e, 1), "올라" if q > 0 else "내려", c] for t, e, q, c in zip(g.date, g.err, g.res, g.cause)]
        w = wt[wt["item"] == i].assign(date=lambda q: pd.to_datetime(q.date)).drop(columns="item").set_index("date").dropna(axis=1, how="all")
        w = w[~w.index.duplicated()].reindex(d).iloc[::5]
        w = w.dropna(how="all")
        o["w"] = {"names": [EX.get(c, c) for c in w], "days": [str(t.date()) for t in w.index], "v": [num(v, 3) for v in w.to_numpy()]}
        info = []
        for n, f in st.items():
            a, b, c = n.split("|")
            if a in (i, "all") or (a == "garlic" and i == "clove"):
                yoy = f.x - f.x.shift(12)
                secret = c in ("재고",) or b == "도축 마릿수" or b == "가락 반입량"          # 재배포 조건을 확인하지 못한 값은 달만 보인다
                info.append([b, [[str(pd.Timestamp(k).date()), str(p), None if secret or not np.isfinite(v) else round(float(np.expm1(v) * 100), 1)] for p, k, v in zip(f.index, f.known, yoy) if pd.Timestamp(k) >= pd.Timestamp("2021-09-01")]])
        o["info"] = info
        out[i] = o
    p = pd.read_parquet(OUT / "purchase13_week.parquet")
    base = p[p.way == "주 1회 고정"].set_index("date").used
    buy = {"days": [str((t + pd.Timedelta(days=15)).date()) for t in base.index], "ways": {k: num(((base - g.set_index("date").used).cumsum() / base.cumsum() * 100), 3) for k, g in p.groupby("way") if k != "주 1회 고정"}}
    a = pd.read_csv(OUT / "agent13_learn.csv")
    ag = {i: {w: {c: num(g[c]) for c in ("price", "weekly_move", "short", "hold", "trend", "buffer", "store")} for w, g in q.groupby("way")} for i, q in a.groupby("item")}
    v = pd.read_csv(OUT / "agent13_moments.csv")
    v = v[v.period == "head"].assign(part=lambda q: np.where(q.moment.str.startswith("q_"), "행동", "가격")).groupby(["item", "way", "part"]).distance.mean().round(3).reset_index()
    return {"ko": {k: KO[k] for k in SIX}, "items": out, "buy": buy, "agents": ag, "fit": v.to_dict("records")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    o = ap.parse_args().out
    t = (HERE / "replay13.html").read_text(encoding="utf8")
    j = json.dumps(build(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    open(o, "w", encoding="utf8").write(t.replace("/*DATA*/null", j))
    print(o, round(len(j) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
