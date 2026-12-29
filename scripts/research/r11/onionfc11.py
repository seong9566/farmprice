"""양파 가상 시장을 '그날 알던 값'으로 세워 앞날을 돌린다. 과거 시험과 실전이 같은 함수(state_at → simulate)를 쓴다.

    python scripts/research/r11/onionfc11.py --first 2016-07 --out onion_sim.parquet     # 기준일(22일, 말일)마다 1~13달 뒤 예측
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import onion11 as O

STORE = 0.30  # 입고가에서 출고 손익분기까지 더해지는 로그 비용. 월보의 '출고원가 ÷ 입고가'(450/360, 850/600)에서


@lru_cache
def daily() -> pd.Series:
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    s = s[s.key == "onion"]
    return pd.Series(s.x.to_numpy(), pd.DatetimeIndex(s.date)).sort_index()


@lru_cache
def month_price() -> pd.Series:
    x = daily()
    return np.log(np.exp(x).groupby(x.index.to_period("M")).mean())


@lru_cache
def ppi() -> pd.Series:
    d = pd.read_csv(D.W / "raw/ppi/onion.csv")
    return pd.Series(np.log(d["index"].to_numpy(float)), pd.PeriodIndex(d.month.astype(str).str[:4] + "-" + d.month.astype(str).str[4:], freq="M"))


@lru_cache
def stats() -> pd.DataFrame:
    k = D.production()
    k = k.assign(y=k.PRD_DE.astype(int), v=pd.to_numeric(k.DT, errors="coerce"))
    p = k.pivot_table(index="y", columns="ITM_NM", values="v")
    return pd.DataFrame({"area": p["양파:면적"], "q": p["양파:생산량"] / 1000})


def crop_of(o: pd.Timestamp) -> int:
    """기준일에 팔리는 연산. 7월부터 그해 연산."""
    return o.year if o.month >= 7 else o.year - 1


def supply(c: int, o: pd.Timestamp) -> tuple[float, float, str]:
    """(연산 c의 생산량 ÷ 직전 다섯 해 평균의 로그, 불확실성, 근거). o까지 알려진 것만."""
    t = stats()
    hist = t.q.loc[c - 5:c - 1]
    if o < pd.Timestamp(c - 1, 7, 26):
        hist = t.q.loc[c - 6:c - 2]
    if len(hist) < 4:
        return np.nan, np.nan, "없음"
    mean = np.log(hist.mean())
    if o >= pd.Timestamp(c, 7, 26) and c in t.q.index:
        return float(np.log(t.q[c]) - mean), 0.02, "통계청 생산량"
    b = D.onion_behav()
    b = b[(b.known <= o) & (b.value.notna())]
    pf = b[(b.type == "production_forecast") & (b["pub"] >= pd.Timestamp(c - 1, 12, 1)) & (b["pub"] < pd.Timestamp(c, 8, 1)) & b.unit.fillna("").str.contains("천톤")]
    big, small = pf[pf.value >= 850], pf[pf.value < 300]
    if len(big):
        r = big.sort_values("known").iloc[-1]
        total = r.value + (0 if c <= 2014 else (small.sort_values("known").value.iloc[-1] if len(small) else 170))
        return float(np.log(total) - mean), 0.07, "월보 생산량 전망"
    pl = b[b.type.isin(["plant_intent", "plant_actual"]) & (b["pub"] >= pd.Timestamp(c - 1, 7, 25)) & (b["pub"] < pd.Timestamp(c, 7, 1)) & b.unit.fillna("").str.contains("%") & ~b.unit.fillna("").str.contains("조생")]
    if len(pl) and c - 1 in t.area.index:
        r = pl.sort_values("known").iloc[-1]
        area = np.log(t.area[c - 1]) + np.log1p(r.value / 100)
        yld = np.log((hist / t.area[hist.index]).mean())
        return float(area + yld - mean), 0.10 if r.type == "plant_intent" else 0.09, "월보 재배면적"
    return 0.0, 0.14, "평년"


@lru_cache
def elasticity(year: int) -> float:
    """year년 이전 연산만으로: 7~이듬해 3월 평균 생산자물가의 평년 대비 ~ 생산량의 평년 대비."""
    p, t, rows = ppi(), stats(), []
    val = {c: p[pd.Period(f"{c}-07", "M"):pd.Period(f"{c + 1}-03", "M")].mean() for c in range(1981, year)}
    for c in range(1990, year - 1):
        x = np.log(t.q[c]) - np.log(t.q.loc[c - 5:c - 1].mean())
        rows.append((x, val[c] - np.mean([val[c - j] for j in range(1, 6)])))
    a = np.array(rows)
    x, y = a[:, 0], a[:, 1]
    b = np.polyfit(x, y, 1)[0]
    return float(np.clip(0.8 * b + 0.2 * -1.5, -3.0, -0.6))


COST = {}


def intake_price(c: int, o: pd.Timestamp) -> float:
    b = D.onion_behav()
    q = b[(b.type == "intake_price") & (b.known <= o) & (b["pub"] >= pd.Timestamp(c, 6, 1)) & (b["pub"] <= pd.Timestamp(c, 10, 31)) & b.value.between(200, 2000)].sort_values("known")
    if len(q):
        return float(np.log(q.value.iloc[-1]))
    m = month_price()
    k = m[(m.index >= pd.Period(f"{c}-06", "M")) & (m.index <= pd.Period(f"{c}-07", "M")) & (m.index < o.to_period("M"))]
    return float(k.mean() - 0.45) if len(k) else np.nan


def calendar(o: pd.Timestamp, years: int = 6) -> dict:
    """평년 누적 출고율(월말 기준으로 맞춤). 최근 여섯 연산, o까지 알려진 줄만."""
    r = D.latest(D.release(), o).dropna(subset=["frac"])
    c = crop_of(o)
    f = {}
    for m, s in O.MONTH_END.items():
        v = []
        for y in range(c - years, c):
            g = r[r.crop_year == y].sort_values("sd")
            if len(g) >= 4:
                v.append(np.interp(s, [0, 30, *g.sd, 305], [0, 0.01, *g.frac, 1.0]))
        f[m] = float(np.mean(v)) if v else {8: 0.075, 9: 0.17, 10: 0.29, 11: 0.43, 12: 0.57, 1: 0.70, 2: 0.82, 3: 0.93}[m]
    return f


def state_at(o: pd.Timestamp) -> O.State:
    x = daily()[:o]
    c, now = crop_of(o), float(np.log(np.exp(x[x.index > x.index[-1] - pd.Timedelta(days=7)]).mean()))
    m = month_price()
    m = m[m.index < o.to_period("M")]
    normal = np.array([m[m.index.month == k][-5:].mean() for k in range(1, 13)])
    q_old, _, src_old = supply(c, o)
    q_new, unc, src_new = supply(c + 1, o)
    r = D.latest(D.release(), o)
    past = r[(r.crop_year < c) & r.in_kt.notna()].drop_duplicates("crop_year", keep="last").in_kt
    norm_in = float(past[-5:].mean()) if len(past) else 640.0
    mine = r[r.crop_year == c].dropna(subset=["stock_kt"]).sort_values("sd")
    st = D.latest(D.onion_stock(), o)
    ins = st[(st.crop_year == c) & (st.kind == "this") & st.in_kt.notna()].sort_values("known")
    intake = float(ins.in_kt.iloc[-1]) if len(ins) else norm_in * float(np.exp(0.6 * q_old))
    cal = calendar(o)
    done, _ = O.planned(cal, o.month) if o.month not in (4, 5, 6) else (1.0, 0)
    if len(mine):
        g = mine.iloc[-1]
        f_then = float(np.interp(g.sd, [0, 30, *[O.MONTH_END[k] for k in O.MONTH_END], 305], [0, 0.01, *[cal[k] for k in O.MONTH_END], 1.0]))
        shift = O.logit(np.clip(g.frac, 0.01, 0.99)) - O.logit(f_then) if np.isfinite(g.frac) else 0.0
        done = float(O.sigm(O.logit(done) + shift)) if o.month not in (4, 5, 6) else 1.0
        stock = float(g.stock_kt) * max(1 - done, 0.0) / max(1 - (g.frac if np.isfinite(g.frac) else f_then), 1e-3) if o.month not in (4, 5, 6) else (float(g.stock_kt) * 0.1 if o.month == 4 else 0.0)
        stock = min(stock, intake)
    else:
        stock = intake * (1 - done) * 0.93 if o.month not in (4, 5, 6) else 0.0
    imp = D.factor_known("onion", "수입량(신선)")
    imp = imp[imp.known <= o].value / 1e6 if imp.value.max() > 1e6 else imp[imp.known <= o].value / 1e3
    n_imp = np.array([imp[imp.index.month == k][-5:].mean() for k in range(1, 13)])
    dev = float(np.log(max(imp.iloc[-1], 0.05) / max(n_imp[imp.index[-1].month - 1], 0.05))) if len(imp) else 0.0
    cost = intake_price(c, o) + STORE
    marg = []
    for y in range(max(c - 8, 2010), c):
        k = m[pd.Period(f"{y}-11", "M"):pd.Period(f"{y + 1}-03", "M")]
        if len(k) == 5:
            marg.append(k.mean() - intake_price(y, o) - STORE)
    last_margin = marg[-1] - np.mean(marg[:-1]) if len(marg) > 2 else 0.0
    fresh = float(max(stats().q.loc[c - 5:c - 1].mean() - norm_in, 300))
    return O.State(month=o.month, price=now, normal=normal, q_old=q_old, q_new=q_new, stock=stock, intake=intake, norm_intake=norm_in, cal=cal, fresh=fresh, imports=n_imp, imp_dev=float(np.clip(dev, -1.5, 1.5)), cost=cost,
                   last_margin=float(last_margin), capacity=float(past.max() * 1.15) if len(past) else 850.0, released=float(done), q_unc=unc, seen={"q_old": src_old, "q_new": src_new, "crop": c, "stock_known": len(mine) > 0})


@lru_cache
def behaviour(year: int) -> tuple:
    """출고 행동 계수: 누적 출고율 로짓의 평년 대비 편차 ~ 가을 이익, 지난 연산 이익, 입고 규모. 그해 1월 1일까지 알려진 연산으로 릿지(0 쪽으로 당김)."""
    o, rows = pd.Timestamp(year, 1, 1), []
    r = D.latest(D.release(), o).dropna(subset=["frac"])
    mp = month_price()
    for g in r.itertuples():
        if g.crop_year < 2011 or g.m not in (10, 11, 2, 3):
            continue
        prev = [np.interp(g.sd, [0, 30, *h.sd, 305], [0, 0.01, *h.frac, 1.0]) for y, h in r[r.crop_year.between(g.crop_year - 5, g.crop_year - 1)].sort_values("sd").groupby("crop_year") if len(h) >= 3]
        if not prev:
            continue
        s = state_at(pd.Timestamp(g.crop_year, 10, 25)) if g.crop_year < year else None
        aut = mp[pd.Period(f"{g.crop_year}-09", "M"):pd.Period(f"{g.crop_year}-10", "M")].mean()
        rows.append((O.logit(g.frac) - np.mean([O.logit(v) for v in prev]), aut - s.cost, -s.last_margin, -np.log(s.intake / s.norm_intake)))
    a = np.array(rows)
    if len(a) < 12:
        return 0.0, 0.0, 0.0
    X, y = a[:, 1:] - a[:, 1:].mean(axis=0), a[:, 0] - a[:, 0].mean()
    w = np.linalg.solve(X.T @ X + 1.0 * np.eye(3), X.T @ y)
    return tuple(float(v) for v in w)


@lru_cache
def area_response(year: int) -> float:
    """농민의 면적 반응: 지난해 값이 평년보다 1% 높으면 면적이 몇 % 느나. 그해 1월 1일까지 알려진 연도만(1990~)."""
    p = ppi()
    p = p.groupby(p.index.year).mean()
    d = pd.DataFrame({"da": np.log(stats().area).diff(), "p": (p - p.rolling(5).mean().shift(1)).shift(1)}).dropna()
    d = d[(d.index >= 1990) & (d.index < year)]
    return float(np.clip((d.da * d.p).sum() / ((d.p**2).sum() + 0.2), 0, 1.0)) if len(d) >= 10 else 0.4


def params_at(o: pd.Timestamp, **kw) -> O.Params:
    gm, gl, gs = behaviour(o.year)
    return replace(O.Params(beta=elasticity(o.year), area_e=area_response(o.year), g_margin=gm, g_loss=gl, g_stock=gs), **kw)


def run(origins, horizon: int = 13, **kw) -> pd.DataFrame:
    rows = []
    for o in origins:
        s, p = state_at(o), params_at(o, **{k: v for k, v in kw.items() if k in O.Params.__dataclass_fields__})
        r = O.simulate(s, p, horizon, paths=kw.get("paths", 200), firms=kw.get("firms", 20), seed=11)
        q = np.quantile(r["price"], [0.1, 0.5, 0.9], axis=0)
        for h in range(horizon):
            rows.append({"origin": o, "k": h + 1, "goal": str(o.to_period("M") + h + 1), "now": s.price, "sim": q[1, h], "lo": q[0, h], "hi": q[2, h], "release": r["release"][:, h].mean(), "stock": r["stock"][:, h].mean(), "imports": r["imports"][:, h].mean(), "q_old": s.q_old, "q_new": s.q_new, "src_new": s.seen["q_new"], "gap": r["ledger_gap"]})
    return pd.DataFrame(rows)


def origins(first: str, last: str) -> list[pd.Timestamp]:
    out = []
    for m in pd.period_range(first, last, freq="M"):
        out += [pd.Timestamp(m.year, m.month, 22), m.end_time.normalize()]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2013-07")
    ap.add_argument("--last", default="2021-11")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = run(origins(a.first, a.last))
    d.to_parquet(a.out)
    print(len(d), "장부 차이 최대", d.gap.max())
