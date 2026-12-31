"""H3. 돼지·양파 시장 디지털 트윈. 월 단위 물량의 흐름(생산 → 저장 → 수입 → 소비)을 따라가며 값이 수급에서 정해진다.

    python twin15.py fit | back | shock | scen

값의 식 (로그, 평년 대비):  p_t = z_t − φ·s_t
  s_t : 시장에 나온 물량(국산 출하 + 수입 + 비축·저장 방출)의 평년 대비
  z_t : 수요와 관행(물량으로 설명되지 않는 몫). 기준일의 가격에 맞춰 놓고 달마다 ρ배로 줄어든다
참여자: 생산자(출하 앞당김, 값에 따른 번식·재배면적), 저장업자(값이 오를수록 더 냄, 부패), 수입업자(값과 환율에 두 달 늦게 반응), 유통업자(산지값의 일부만 소매에 옮김), 소비자(탄력성 1/φ), 정부(비축).
관측으로 맞춘 값과 가정한 값은 twin15_params.csv에 나눠 적는다.
"""

from __future__ import annotations

import functools
import glob
import json
import sys

import numpy as np
import pandas as pd
from common15 import (
    DEV,
    HEAD,
    OUT,
    RAW,
    P,
    R,
    W,
    ape,
    holm,
    judge,
    log,
    origin,
    state,
    without_top2,
)

sys.path.insert(1, str(R / "r11"))
HZ = 13


# ───────────────────────────── 관측 자료 ─────────────────────────────
@functools.lru_cache
def price(i: str) -> pd.Series:
    """월평균 로그 가격. 돼지는 2005년, 양파는 2010년부터."""
    if i == "pork":
        from price15 import month_price
        return month_price(i)
    s = daily(i)
    return np.log(np.exp(s).groupby(s.index.to_period("M")).mean()).asfreq("M")


@functools.lru_cache
def daily(i: str) -> pd.Series:
    d = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    return d[d.key.astype(str) == i].set_index("date").x.sort_index()


@functools.lru_cache
def customs(i: str) -> pd.DataFrame:
    """월 수입량(톤)과 단가(달러/kg). 다음 달 15일에 안다."""
    rows = {}
    for f in glob.glob(str(RAW / f"customs_trade/{i}/*.jsonl")):
        for x in open(f, encoding="utf8"):
            r = json.loads(x)
            hs, y = str(r["hsCd"]), str(r["year"])
            if len(y) == 7 and hs.startswith({"pork": "0203", "onion": "0703"}[i]):
                rows[(y, hs, r["statCd"])] = (float(r["impWgt"]) / 1000, float(r["impDlr"]))
    d = pd.DataFrame(rows, index=["ton", "usd"]).T
    d = d[d.index.get_level_values(2) != "-"] if "-" in d.index.get_level_values(2) else d
    g = d.groupby(level=0).sum()
    g.index = pd.PeriodIndex(g.index.str.replace(".", "-"), freq="M")
    return g.assign(unit=g.usd / g.ton / 1000).sort_index().asfreq("M")


@functools.lru_cache
def factor(n: str, i: str = "all", f: str = "import") -> pd.Series:
    d = pd.read_csv(W / f"factors/{f}.csv")
    d = d[(d["item"] == i) & (d.factor == n)].drop_duplicates("month")
    return pd.Series(d.value.astype(float).to_numpy(), pd.PeriodIndex(d.month, freq="M")).sort_index().asfreq("M")


def yoy_dev(x: pd.Series, k=3) -> pd.Series:
    """지난 k해 같은 달의 평균과의 차이."""
    return x - pd.concat([x.shift(12 * j) for j in range(1, k + 1)], axis=1).mean(axis=1, skipna=False)


@functools.lru_cache
def pork_supply() -> tuple[pd.Series, pd.DataFrame]:
    """영업일을 뺀 도축의 평년 대비: 실제와, herd15가 기준일마다 낸 전망."""
    t = pd.read_parquet(OUT / "herd15_pred.parquet")
    t = t[t["item"].astype(str) == "pork"].copy()
    t["o"], t["g"] = pd.PeriodIndex(t.o.astype(str), freq="M"), pd.PeriodIndex(t.g.astype(str), freq="M")
    from herd15 import slaughter
    y = slaughter()["pork"]
    cal = t[t.h == 0].set_index("g").cal
    x = (y - cal).asfreq("M")
    act = yoy_dev(x)
    nrm = x - act
    t["dev"] = [m - c - nrm.get(g, np.nan) for m, c, g in zip(t.m, t.cal, t.g)]
    far = t[t.h == 12]                                                          # 열두 달 뒤는 그달의 최근 편차가 이어진다고 본다
    t.loc[far.index, "dev"] = [t[(t.o == o) & (t.h == 11)].dev.iloc[0] for o in far.o]
    return act, t.pivot_table(index="o", columns="h", values="dev")


@functools.lru_cache
def import_dev(i: str) -> pd.Series:
    x = np.log(customs(i).ton.clip(lower=1))
    x = x.rolling(3, min_periods=2).mean() if i == "pork" else np.log(np.exp(x).rolling(3, min_periods=2).mean())
    return yoy_dev(x)


# ───────────────────────────── 행동 식 ─────────────────────────────
def importer(i: str, upto: pd.Period) -> tuple[float, float, float]:
    """수입량의 평년 대비 = a·(두 달 전 국내 값의 평년 대비) − b·(두 달 전 환율×단가의 평년 대비) + 관성."""
    m, p = import_dev(i), yoy_dev(price(i))
    land = yoy_dev(np.log(customs(i).unit) + np.log(factor("원/달러 환율(월평균)")))
    d = pd.DataFrame({"y": m, "p": p.shift(2), "l": land.shift(3), "ar": m.shift(3)}).dropna()[: upto - 2]
    if len(d) < 30:
        return (0.3, 0.3, 0.4) if i == "pork" else (1.0, 0.5, 0.3)
    X, pr = d[["p", "l", "ar"]].to_numpy(), np.array([0.3, -0.3, 0.4])
    L = np.diag([0.3, 0.3, 0.3])
    b = np.linalg.solve(X.T @ X + L, X.T @ d.y.to_numpy() + L @ pr)
    return float(np.clip(b[0], 0, 2)), float(np.clip(-b[1], 0, 1.5)), float(np.clip(b[2], 0, 0.85))


@functools.lru_cache
def sow_response(upto: int = 2022) -> float:
    """모돈(8개월 이상 암컷)의 전년비가 앞 두~네 분기의 (돼지 값 ÷ 사료값) 전년비에 반응하는 정도."""
    from herd15 import herd
    h = herd()["pork"]["8개월이상:암컷"].dropna()
    m = price("pork") - np.log(factor("생산자물가 양돈용 배합사료", "pork", "cost"))
    yy = (m - m.shift(12)).rolling(6).mean()
    d = pd.DataFrame({"y": h, "x": [yy.get(k - 6, np.nan) for k in h.index]}, index=h.index).dropna()
    d = d[(d.index.year < upto) & (d.index.year != 2011)]                        # 구제역 살처분 해는 값에 대한 반응이 아니므로 뺌
    return float(np.clip((d.x * d.y).sum() / ((d.x**2).sum() + 0.05), 0, 0.5))


def share(i: str) -> tuple[float, float]:
    """시장 물량 가운데 국산과 수입의 몫. 돼지는 정육 기준(도체 86kg×정육률 0.7), 수입은 대체 정도 0.5를 곱해 센다."""
    if i == "pork":
        return 0.80, 0.20 * 0.5 / 0.5 * 0.5
    return 0.93, 0.07


# ───────────────────────────── 양파의 저장 ─────────────────────────────
@functools.lru_cache
def onion_mod():
    import data11
    import onionfc11
    return data11, onionfc11


HAZ = {4: 1.0, 5: 1.0, 6: 1.0, 7: 1.0}


@functools.cache
def onion_state(o: pd.Period) -> dict:
    """기준일에 아는 연산별 생산(평년 대비)과 저장 재고(평년 대비), 평년 출고 계획."""
    D, F = onion_mod()
    day = origin(o)
    c = F.crop_of(day)
    q = {}
    for k in (c - 1, c, c + 1):
        v, sd, src = F.supply(k, day)
        q[k] = (0.0, 0.15, "없음") if not np.isfinite(v) else (v, sd, src)
    r = D.latest(D.release(), day)
    r = r[r.stock_kt.notna()]
    me = r[r.crop_year == c].sort_values("sd")
    st = None
    if len(me):
        z = me.iloc[-1]
        old = r[(r.m == z.m) & (r.crop_year < c) & (r.crop_year >= c - 5)].stock_kt
        if len(old) >= 3:
            st = float(np.log(z.stock_kt) - np.log(old).mean())
    if len(me) == 0 or st is None:
        st = q[c][0]
    f = F.calendar(day)
    e = [0.02, *[f[m] for m in (8, 9, 10, 11, 12, 1, 2, 3)]]
    e = np.clip(np.maximum.accumulate(e), 0, 0.985)
    haz = dict(zip((8, 9, 10, 11, 12, 1, 2, 3), (np.diff(e) / (1 - e[:-1])).clip(0.02, 0.95)))
    haz[3] = 0.85
    return {"c": c, "q": q, "stock": st, "haz": haz}


# ───────────────────────────── 트윈 ─────────────────────────────
PAR0 = {"pork": {"phi": 1.8, "rho": 0.85, "hold": 0.10, "retail": 0.3}, "onion": {"phi": 1.8, "rho": 0.75, "hold": 0.1, "retail": 0.4}}


def simulate(i: str, o: pd.Period, p0, s0, dom, imp0, par: dict, H=HZ, shock: dict | None = None, stock=0.0, nextq=0.0, haz=None, n=1, rng=None, noise=0.0) -> dict:
    """기준 달 o부터 H달. 모든 값은 평년 대비 로그. dom[h]: 국산 생산·출하의 평년 대비(외부에서 줌), shock: 달별 충격의 배열.

    shock 열쇠: dom(생산·출하), ship(출하만 앞당김: 뒤에서 뺌), imp(수입), fx(환율), feed(사료값), dem(수요), gov(정부 방출, 평년 물량 대비 몫), stock(저장 재고 한 번에)
    """
    sh = shock or {}
    g = lambda k, h: float(np.asarray(sh.get(k, np.zeros(H + 1)))[h])
    wd, wi = par["wd"], par["wi"]
    a, b, ar = par["imp"]
    z = np.full(n, p0 + par["phi"] * s0)
    p = np.full((H + 1, n), np.nan)
    p[0] = p0
    q = {k: np.zeros((H + 1, n)) for k in ("dom", "imp", "s", "stock", "retail", "sow", "cons")}
    im = np.full(n, imp0)
    q["imp"][0], q["s"][0], q["dom"][0] = imp0, s0, dom[0]
    r = np.full(n, stock + g("stock", 0))                                        # 저장 재고(평년 대비 로그)
    debt = np.zeros(n)                                                           # 앞당겨 낸 물량(뒤에서 뺄 몫)
    margin = np.zeros((H + 1, n))
    for h in range(1, H + 1):
        m = (o + h).month
        prev = p[h - 1]
        d = np.full(n, float(dom[h]) + g("dom", h))
        if i == "pork":
            if h >= 11:                                                          # 번식을 바꾼 결과는 열 달 넘어 나온다
                d = d + par["sow"] * margin[1 : h - 9].mean(axis=0)
            move = par["hold"] * np.clip(prev - (p[h - 2] if h > 1 else p0), -0.2, 0.2)   # 값이 오르면 조금 일찍 냄
            d = d + move - debt + g("ship", h)
            debt = move + max(g("ship", h), 0) * 0.5
        else:
            new = m in (4, 5, 6, 7)
            if new:                                                              # 햇양파: 밭에서 바로 나옴. 저장분은 새 연산으로 바뀜
                if m >= 6:
                    r = np.full(n, nextq + sum(g("dom", k) for k in range(1, h + 1)) / max(h, 1)) + g("stock", h)
                d = (np.full(n, nextq + g("dom", h)) if m >= 5 else 0.5 * r + 0.5 * (nextq + g("dom", h))) + g("ship", h)
            else:                                                                # 저장업자: 평년 계획 × 값에 대한 반응. 더 낸 만큼 뒤가 준다
                r = r + g("stock", h) if h > 0 else r
                k = np.clip(haz[m] * np.exp(par["hold"] * np.clip(prev, -0.7, 0.7) + g("ship", h)), 0.01, 0.93)
                d = r + np.log(k / haz[m]) + g("dom", h)
                r = r + np.log((1 - k) / (1 - haz[m]))
                r = np.clip(r, -1.6, 1.0)
        cost = g("fx", max(h - 3, 0))
        pl = p[h - 2] if h >= 2 else np.full(n, p0)
        im = ar ** (1 / 3) * im + (1 - ar ** (1 / 3)) * ((a * pl - b * cost) / max(1 - ar, 0.2)) if True else im
        iq = im + g("imp", h)
        s = np.log(wd * np.exp(d) + wi * np.exp(iq) + g("gov", h)) - np.log(wd + wi)
        if i == "onion" and m == 6:                                              # 새 연산: 묵은 해의 사정은 일부만 이어진다
            z = z * par.get("cut", 1.0)
        z = par["rho"] * z + (rng.normal(0, noise, n) if rng is not None and noise else 0)
        x = z + g("dem", h) * par["phi"] - par["phi"] * s
        p[h] = np.clip(x, -1.5, 1.8)
        margin[h] = p[h] - 0.6 * g("feed", h)                                    # 사료비는 생산비의 약 60%
        q["dom"][h], q["imp"][h], q["s"][h], q["stock"][h] = d, iq, s, r
        q["retail"][h] = par["retail"] * p[h] + (1 - par["retail"]) * q["retail"][h - 1] * 0.5
        q["cons"][h] = s
        q["sow"][h] = par.get("sow", 0) * margin[1 : h + 1].mean(axis=0)
    return {"p": p, **q}


# ───────────────────────────── 과거 시험 ─────────────────────────────
@functools.cache
def start(i: str, o: pd.Period) -> dict | None:
    """기준일에 알던 것만으로 시작 상태를 만든다."""
    x, day = price(i), origin(o)
    s = daily(i)[:day]
    s = s[s.index >= o.start_time]
    now = np.log(np.exp(s).mean()) if len(s) >= 5 else (x.get(o, np.nan) if i == "pork" and o < P("2019-07") else np.nan)
    if i == "pork" and len(s) < 5 and o >= P("2010-01"):
        s = daily(i)[:day]
        s = s[s.index >= o.start_time]
        now = np.log(np.exp(s).mean()) if len(s) >= 3 else x.get(o, np.nan)
    h = x[: o - 1]
    if len(h) < 48 or not np.isfinite(now):
        return None
    wk = float(np.log(np.exp(daily(i)[:day][-5:]).mean())) if len(daily(i)[:day]) else now
    # 평년: 지난 다섯 해의 계절(12달 이동평균과의 차이) + 지난 서른여섯 달 수준
    c = pd.concat([h, pd.Series([now], pd.PeriodIndex([o]))])
    dt = c - c.rolling(12).mean().shift(-6)
    sea = {m: dt[dt.index.month == m].dropna()[-5:].mean() for m in range(1, 13)}
    lev = (h[-36:] - [sea[m] for m in h[-36:].index.month]).mean()
    nrm = np.array([lev + sea[(o + k).month] for k in range(HZ + 1)])
    im = import_dev(i)[: o - 2].dropna()
    imp0 = float(im.iloc[-1]) if len(im) else 0.0
    if i == "pork":
        act, f = pork_supply()
        if o not in f.index:
            return None
        dom = f.loc[o].reindex(range(HZ + 1)).ffill().fillna(0).to_numpy()
        return {"p0": wk - nrm[0], "dom": dom, "imp0": np.clip(imp0, -0.5, 0.5), "nrm": nrm, "now": wk, "kw": {}}
    q = onion_state(o)
    c_ = q["c"]
    return {"p0": wk - nrm[0], "dom": np.zeros(HZ + 1), "imp0": float(np.clip(imp0, -1, 1)), "nrm": nrm, "now": wk, "kw": {"stock": q["stock"], "nextq": q["q"][c_ + 1][0], "haz": q["haz"]}, "s_now": q["stock"] if o.month in (8, 9, 10, 11, 12, 1, 2, 3) else q["q"][o.year][0] if o.month in (4, 5, 6) else q["q"][c_][0]}


@functools.cache
def behave(i: str, yr: int) -> dict:
    return {"imp": importer(i, P(f"{yr}-01")), "sow": sow_response(yr) if i == "pork" else 0.0, "wd": share(i)[0], "wi": share(i)[1]}


def run1(i: str, o: pd.Period, phi, rho, hold=None, cut=1.0, **k) -> dict | None:
    z = start(i, o)
    if z is None:
        return None
    par = {**PAR0[i], **behave(i, o.year), "phi": phi, "rho": rho, "cut": cut}
    if hold is not None:
        par["hold"] = hold
    w = par["wd"] + par["wi"]
    s0 = (par["wd"] * (z["dom"][0] if i == "pork" else z["s_now"]) + par["wi"] * z["imp0"]) / w
    r = simulate(i, o, z["p0"], s0, z["dom"], z["imp0"], par, **z["kw"], **k)
    return {**r, "z": z}


GRID = {"pork": [(f, r, 1.0) for f in (0.0, 0.1, 0.25, 0.5, 1.0) for r in (0.7, 0.8, 0.88, 0.94)], "onion": [(f, r, c) for f in (0.0, 0.5, 1.0, 1.5, 2.0) for r in (0.8, 0.88, 0.94) for c in (1.0, 0.5, 0.2)]}


def paths(i: str) -> pd.DataFrame:
    """기준 달 × 격자의 1~12달 뒤 예측(로그)."""
    rows, x = [], price(i)
    for o in pd.period_range("2012-01" if i == "pork" else "2014-02", "2026-11", freq="M"):
        for f, r, c in GRID[i]:
            q = run1(i, o, f, r, cut=c)
            if q is None:
                break
            y = q["p"][:, 0] + q["z"]["nrm"]
            rows += [{"o": o, "h": h, "g": o + h, "phi": f, "rho": r, "cut": c, "m": y[h], "y": x.get(o + h, np.nan), "sea": q["z"]["now"] + q["z"]["nrm"][h] - q["z"]["nrm"][0], "now": q["z"]["now"]} for h in range(1, 13)]
    return pd.DataFrame(rows)


BAND = {1: "1~2", 2: "1~2", 3: "3~5", 4: "3~5", 5: "3~5", **{h: "6~12" for h in range(6, 13)}}


def choose(t: pd.DataFrame) -> pd.DataFrame:
    """해마다 1월에 기간 묶음(1~2, 3~5, 6~12달)마다 φ·ρ·cut을 다시 고른다: 그때까지 정답이 나온 줄에서 평균 오차가 가장 작은 것."""
    out, t = [], t.assign(e=(t.m - t.y).abs(), band=t.h.map(BAND))
    for yr in range(2016, 2028):
        for b, u in t.groupby("band"):
            f, r, c = u[(u.g < P(f"{yr - 1}-12")) & u.y.notna()].groupby(["phi", "rho", "cut"]).e.mean().idxmin()
            out.append(u[(u.o.dt.year == yr) & (u.phi == f) & (u.rho == r) & (u.cut == c)].assign(pick=f"{f}/{r}/{c}"))
    return pd.concat(out)


def back() -> None:
    from price15 import refs, truth

    rows, picks, keep = [], [], []
    for i in ("pork", "onion"):
        z = choose(pd.read_parquet(OUT / f"twin15_paths_{i}.parquet"))
        picks.append(z.groupby([z.o.dt.year, "band"]).pick.first().rename("φ/ρ/새 연산에 남는 몫").reset_index().assign(item=i))
        z = z.merge(refs(i)[["h", "g", "r12"]], on=["h", "g"], how="left")
        z["y"] = truth(i).reindex(z.g).to_numpy()                                 # 정답은 앞 차수와 같은 줄로
        z["mix"] = (z.m + z.r12) / 2
        z["goal"] = z.g.astype(str)
        keep.append(z.assign(item=i).drop(columns=["o", "g"]))
        for n, per in (("개발", DEV), ("평가", HEAD)):
            v = z[z.goal.between(*per) & z.y.notna() & z.r12.notna()]
            for h in (1, 3, 6, 9, 12):
                q = v[v.h == h]
                for c, r in (("m", "r12"), ("mix", "r12"), ("m", "sea")):
                    x = {"item": i, "기간": n, "h": h, "모델": {"m": "트윈", "mix": "트윈+12차"}[c], "기준": {"r12": "12차", "sea": "평년 계절"}[r], **judge(q[c], q[r], q.y, q.goal, 6 if h >= 3 else 1), "drop2": without_top2(q[c], q[r], q.y, q.goal)}
                    rows.append(x)
                    log("H3 트윈", f"{i} h{h} {x['모델']} 대 {x['기준']}", n, "MAPE", x["cand"])
    r = pd.DataFrame(rows)
    m = (r.기간 == "평가") & (r.기준 == "12차") & r.h.isin([1, 3, 6])
    r.loc[m, "p_holm"] = holm(r.p[m])
    r["state"] = [state(x, x["p_holm"], x["drop2"]) if x["p_holm"] == x["p_holm"] else "참고" for x in r.to_dict("records")]
    r.to_csv(OUT / "twin15_back.csv", index=False)
    pd.concat(picks).to_csv(OUT / "twin15_picks.csv", index=False)
    pd.concat(keep).to_parquet(OUT / "twin15_pred.parquet")
    print(r[["item", "기간", "h", "모델", "기준", "n", "ref", "cand", "gain_pct", "p", "p_holm", "drop2", "state"]].round(2).to_string())


# ───────────────────────────── 충격 재현과 시나리오 ─────────────────────────────
STRUCT = {"pork": (2.2, 0.5), "onion": (2.1, 0.4)}                            # 가격이 물량에 반응하는 크기(돼지: 2011 구제역 한 건으로 어림한 가정, 양파: 2010~2025 연산 생산량과 가격의 기울기)


def draws(i: str, n: int, seed=15) -> list[dict]:
    rng = np.random.default_rng(seed)
    b = behave(i, 2027)
    out = []
    for _ in range(n):
        k = lambda s=0.3: float(np.exp(rng.normal(0, s)))
        out.append({**PAR0[i], **b, "phi": max(0.4, rng.normal(*STRUCT[i])), "rho": float(np.clip(rng.normal(0.85, 0.05), 0.6, 0.97)), "hold": PAR0[i]["hold"] * k(0.5), "sow": b["sow"] * k(0.5), "cut": 0.5, "imp": (b["imp"][0] * k(), b["imp"][1] * k(), min(b["imp"][2] * k(0.1), 0.85)), "retail": PAR0[i]["retail"] * k(0.2)})
    return out


def shock() -> None:
    """과거 충격: 그때 실제로 나온 국산 물량의 전년비만 넣고, 값과 수입은 트윈이 정하게 한다. 시작 값은 전년과 같다고 두므로 '물량만으로 설명되는 몫'이다. 실제의 전년비와 견준다."""
    from herd15 import slaughter
    s, D_, F = slaughter()["pork"], *onion_mod()
    q = np.log(F.stats().q)
    ev = [("pork", "2010-12", 9, "2010~2011 구제역(살처분 약 330만 마리)", "계획에 적은 사건"), ("pork", "2012-01", 9, "2012 구제역 뒤 사육 회복", "추가"), ("pork", "2019-09", 6, "2019 아프리카돼지열병", "추가"), ("pork", "2020-01", 9, "2020 코로나19(집밥 수요)", "추가"),
          ("onion", "2014-05", 9, "2014 양파 풍작", "추가"), ("onion", "2015-05", 9, "2015 양파 흉작", "추가"), ("onion", "2018-05", 9, "2018 양파 과잉", "추가"), ("onion", "2019-05", 9, "2019 양파 과잉", "계획에 적은 사건"), ("onion", "2020-12", 3, "2021 봄 양파 부족", "계획에 적은 사건"), ("onion", "2022-05", 9, "2022 양파 흉작", "추가")]
    rows, pa = [], []
    for i, o, H, n, src in ev:
        o, x = P(o), price(i)
        if i == "pork":
            dom = np.array([s.get(o + h, np.nan) - s.get(o + h - 12, np.nan) for h in range(HZ + 1)])
            dom = pd.Series(dom).ffill().fillna(0).to_numpy()
            kw = {}
        else:
            c = o.year if o.month < 7 else o.year
            dq = float(q[c] - q[c - 1])
            if o.month in (12, 1, 2):                                            # 저장분: 그해 재고의 전년비
                r = D_.release()
                a = r[(r.crop_year == c)].set_index("m").stock_kt
                b = r[(r.crop_year == c - 1)].set_index("m").stock_kt
                w = (np.log(a) - np.log(b)).dropna()
                dq = float(w.get(11, w.get(12, w.iloc[-1] if len(w) else dq)))
            dom = np.zeros(HZ + 1)
            f = {8: .07, 9: .1, 10: .12, 11: .17, 12: .22, 1: .27, 2: .4, 3: .6}
            kw = {"stock": dq, "nextq": dq, "haz": {**f, 3: 0.85}}
        p0 = s0 = 0.0                                                            # 물량의 효과만 본다: 시작 값은 전년과 같다고 둠
        P_ = []
        for par in draws(i, 200):
            par = {**par, "cut": 0.3}
            P_.append(simulate(i, o, p0, s0, dom, 0.0, par, **kw)["p"][:, 0])
        P_ = np.array(P_)
        act = np.array([x.get(o + h, np.nan) - x.get(o + h - 12, np.nan) for h in range(HZ + 1)])
        a_, t_ = np.nanmean(act[1 : H + 1]), np.median(P_[:, 1 : H + 1].mean(1)) - p0
        lo, hi = np.quantile(P_[:, 1 : H + 1].mean(1) - p0, [0.1, 0.9])
        ok = "재현됨" if a_ * t_ > 0 and 0.5 <= t_ / a_ <= 2 else "방향만" if a_ * t_ > 0 and abs(t_) > 0.02 else "재현 못함"
        rows.append({"item": i, "사건": n, "정한 때": src, "시작": str(o), "달수": H, "국산 물량 변화(%)": np.expm1(np.mean(dom[1 : H + 1]) if i == "pork" else dq) * 100, "실제 가격 변화(%)": np.expm1(a_) * 100, "트윈 가격 변화(%)": np.expm1(t_) * 100, "트윈 아래(%)": np.expm1(lo) * 100, "트윈 위(%)": np.expm1(hi) * 100, "크기 비": t_ / a_, "판정": ok, "달별 상관": np.corrcoef(np.median(P_, 0)[: H + 1], act[: H + 1])[0, 1]})
        pa += [{"item": i, "사건": n, "h": h, "실제": act[h], "트윈": np.median(P_[:, h]), "lo": np.quantile(P_[:, h], 0.1), "hi": np.quantile(P_[:, h], 0.9)} for h in range(H + 1)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "twin15_shock.csv", index=False)
    pd.DataFrame(pa).to_csv(OUT / "twin15_shock_path.csv", index=False)
    print(r.round(2).to_string())


def arr(v, a=1, b=HZ):
    x = np.zeros(HZ + 1)
    x[a : b + 1] = v
    return x


L = np.log
SCEN = [
    ("생산량 10% 감소", {"dom": arr(L(0.9))}, {"dom": arr(L(0.9))}, "직접"),
    ("출하 물량 15% 증가(석 달)", {"ship": arr(L(1.15), 1, 3)}, {"ship": arr(L(1.15), 1, 3)}, "직접"),
    ("수입 물량 20% 감소", {"imp": arr(L(0.8))}, {"imp": arr(L(0.8))}, "직접"),
    ("환율 10% 상승", {"fx": arr(L(1.1), 0)}, {"fx": arr(L(1.1), 0)}, "직접"),
    ("사료·생산비 20% 상승", {"feed": arr(L(1.2))}, {"feed": arr(0.0)}, "번식 반응"),
    ("대규모 가축 질병(출하 30% 감소, 아홉 달)", {"dom": arr(L(0.7), 1, 9)}, None, "직접"),
    ("폭염·냉해(생산 15% 감소)", {"dom": arr(L(0.96), 1, 3)}, {"dom": arr(L(0.85))}, "가정: 돼지는 여름 석 달 출하 4% 감소"),
    ("저장 물량 조기 소진(재고 30% 감소)", {"gov": arr(-0.03, 1, 3)}, {"stock": arr(L(0.7), 1, 1)}, "가정: 돼지는 냉동 재고가 석 달 3% 덜 풀림"),
    ("정부 비축 방출(평년 물량의 10%, 두 달)", {"gov": arr(0.10, 1, 2)}, {"gov": arr(0.10, 1, 2)}, "직접"),
    ("명절 수요 증가(수요 10%, 한 달)", {"dem": arr(L(1.1), 1, 1)}, {"dem": arr(L(1.1), 1, 1)}, "직접"),
    ("수입 물량 30% 증가(할당관세)", {"imp": arr(L(1.3), 1, 6)}, {"imp": arr(L(1.3), 1, 6)}, "직접"),
    ("경기 침체(수요 5% 감소)", {"dem": arr(L(0.95))}, {"dem": arr(L(0.95))}, "직접"),
    ("질병 + 환율 10% 상승", {"dom": arr(L(0.7), 1, 9), "fx": arr(L(1.1), 0)}, None, "함께"),
    ("흉작 10% + 수입 20% 감소", None, {"dom": arr(L(0.9)), "imp": arr(L(0.8))}, "함께"),
    ("생산 10% 증가(과잉)", {"dom": arr(L(1.1))}, {"dom": arr(L(1.1))}, "직접"),
]


def scen(n=300) -> None:
    o, rows, pa = P("2026-11"), [], []
    good = {"dom": {"pork": "크기까지 견줌(2011 구제역)", "onion": "크기까지 견줌(풍흉작 해)"}}
    for i in ("pork", "onion"):
        z = start(i, o)
        w = share(i)
        s0 = (w[0] * (z["dom"][0] if i == "pork" else z["s_now"]) + w[1] * z["imp0"]) / sum(w)
        D0 = draws(i, n)
        base = [simulate(i, o, z["p0"], s0, z["dom"], z["imp0"], p, **z["kw"]) for p in D0]
        for name, sp, so, how in SCEN:
            sh = sp if i == "pork" else so
            if sh is None:
                continue
            r = [simulate(i, o, z["p0"], s0, z["dom"], z["imp0"], p, shock=sh, **z["kw"]) for p in D0]
            dp = np.array([a["p"][:, 0] - b["p"][:, 0] for a, b in zip(r, base)])
            di = np.array([a["imp"][:, 0] - b["imp"][:, 0] for a, b in zip(r, base)])
            dr = np.array([a["retail"][:, 0] - b["retail"][:, 0] for a, b in zip(r, base)])
            pc = lambda x: np.expm1(x) * 100
            key = set(sh)
            ver = good["dom"][i] if key == {"dom"} else "방향만 근거 있음" if key <= {"ship", "imp", "gov", "dom", "stock"} else "검증 안 된 가정"
            rows.append({"item": i, "시나리오": name, "풀이": how, **{f"{h}달 뒤(%)": pc(np.median(dp[:, h])) for h in (1, 3, 6, 12)}, "가장 큰 변화(%)": pc(np.median(dp, 0)[np.abs(np.median(dp, 0)[1:]).argmax() + 1]), "3달 아래": pc(np.quantile(dp[:, 3], 0.1)), "3달 위": pc(np.quantile(dp[:, 3], 0.9)), "6달 아래": pc(np.quantile(dp[:, 6], 0.1)), "6달 위": pc(np.quantile(dp[:, 6], 0.9)), "수입 변화 6달(%)": pc(np.median(di[:, 6])), "소매가 변화 3달(%)": pc(np.median(dr[:, 3])), "근거": ver})
            pa += [{"item": i, "시나리오": name, "h": h, "mid": pc(np.median(dp[:, h])), "lo": pc(np.quantile(dp[:, h], 0.1)), "hi": pc(np.quantile(dp[:, h], 0.9))} for h in range(HZ + 1)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "twin15_scen.csv", index=False)
    pd.DataFrame(pa).to_csv(OUT / "twin15_scen_path.csv", index=False)
    print(r.round(1).to_string())
    b = []
    for i in ("pork", "onion"):
        q = behave(i, 2027)
        u = lambda n, v, k, t: b.append({"품목": i, "값": n, "크기": v, "구분": k, "근거": t})
        u("가격이 물량에 반응하는 크기 φ", STRUCT[i][0], "가정(사건 1건으로 어림)" if i == "pork" else "관측", "2011 구제역의 도축·가격" if i == "pork" else "통계청 생산량과 7~3월 도매가(2010~2025 연산)")
        u("φ의 불확실성", STRUCT[i][1], "가정", "")
        u("수요·관행이 달마다 남는 몫 ρ", 0.85, "관측", "과거 시험에서 고른 0.8~0.94의 가운데")
        u("수입이 두 달 전 국내 값에 반응", q["imp"][0], "관측", "관세청 월 수입량(2013~)")
        u("수입이 석 달 전 원화 수입 단가에 반응", -q["imp"][1], "관측", "관세청 단가, 한국은행 환율")
        u("수입의 관성(석 달)", q["imp"][2], "관측", "관세청")
        u("국산 물량의 몫", q["wd"], "가정", "정육 기준 자급률과 대체 정도로 어림")
        u("수입의 무게", q["wi"], "가정", "국산과 완전히 바꿔 쓰이지 않는다고 보고 줄임")
        u("값이 오를 때 출하·출고를 앞당기는 정도", PAR0[i]["hold"], "가정", "")
        u("도매가가 소매가로 옮겨 가는 몫", PAR0[i]["retail"], "가정", "11차 돼지 전가율(오를 때 35%, 내릴 때 11%)을 참고")
        if i == "pork":
            u("모돈 수가 값÷사료값에 반응", q["sow"], "관측", "통계청 모돈 수(구제역 해 제외). 반응이 매우 작게 나옴")
            u("사료비가 생산비에서 차지하는 몫", 0.6, "가정", "")
        else:
            u("묵은 해 사정이 새 연산에 남는 몫", 0.5, "관측", "과거 시험에서 고름")
    pd.DataFrame(b).to_csv(OUT / "twin15_params.csv", index=False)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "paths":
        for i in ("pork", "onion"):
            t = paths(i)
            t.to_parquet(OUT / f"twin15_paths_{i}.parquet")
            print(i, len(t), t.o.min(), "모돈 반응", sow_response(), "수입", importer(i, P("2022-01")))
            z = choose(t)
            print(z.groupby(z.o.dt.year).pick.first().to_dict())
            for n, per in (("개발", DEV),):
                v = z[z.g.astype(str).between(*per) & z.y.notna()]
                print(n, v.groupby("h").apply(lambda q: pd.Series({"n": len(q), "twin": ape(q.m, q.y).mean(), "계절": ape(q.sea, q.y).mean(), "그대로": ape(q.now, q.y).mean()}), include_groups=False).round(2).T.to_string())
    {"back": back, "shock": shock, "scen": scen, "paths": lambda: None}[c]()
