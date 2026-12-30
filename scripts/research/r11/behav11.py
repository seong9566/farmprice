"""행동 자체를 앞서 맞히기: 농가 출하(도축), 수입업체 반입, 유통업체 재고, 겉보기 소비, 양파 수입과 출고를 가격과 따로 채점한다.

    python scripts/research/r11/behav11.py --until 2021-12 --out behav_dev      # <out>.csv(점수), <out>_pred.parquet(개별 예측)

견주는 법: 전년 같은 달(ly), 최근 석 달의 전년 대비를 이어 붙인 값(yoy), 다섯 해 같은 달 평균 × 최근 수준(norm), 자기 값만 쓰는 통계식(ar).
행동 모델(beh): ar의 재료에 행동을 일으키는 값(손익, 손실 기억, 상대가격, 해외 단가, 재고, 새끼돼지 수)을 더한 릿지. 해마다 1월 1일까지 알려진 정답으로 다시 배운다.
ref 가운데 가장 나은 것은 정답을 본 뒤 고르므로 행동 모델에 불리한 비교다. 오차는 MAPE(%), 기준일은 매달 22일.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D


warnings.filterwarnings("ignore", category=RuntimeWarning)
HORIZONS = (1, 2, 3, 6)
_KR = holidays.country_holidays("KR", years=range(2009, 2029), language="ko")


def workdays(m: pd.Period) -> int:
    """그 달의 평일 수에서 공휴일을 뺀 값(토요일은 세지 않는다). 임시공휴일은 미리 몰랐을 수 있어 과거에는 조금 후한 가정이다."""
    d = pd.date_range(m.start_time, m.end_time.normalize())
    return int(sum(x.day_of_week < 5 and x.date() not in _KR for x in d))
M = lambda s: pd.PeriodIndex(s, freq="M")


@lru_cache
def pork_base() -> pd.DataFrame:
    """달 × (도축, 수입, 국내산·수입산 재고, 경락가, 수입 단가, 사료값, 새끼돼지, 모돈)."""
    kill = pd.read_csv(D.W / "raw/kmta/slaughter.csv").set_index("month").pork
    kill.index = M(kill.index)
    st = pd.read_csv(D.W / "raw/kmta/pork_stock.csv")
    st["month"] = M(st.month)
    p = st.pivot_table(index="month", columns=["origin", "part"], values="ton")
    d = pd.DataFrame({"kill": kill})
    d["stock_dom"], d["stock_imp"] = p["국내산", "합계"], p["수입산", "합계"]
    d["belly_dom"], d["belly_imp"] = p["국내산", "삼겹살"], p["수입산", "삼겹살"]
    im = D.factor_known("pork", "수입량(전체)").value
    d["imports"] = im / (1e3 if im.median() > 1e6 else 1)  # 톤
    d["imp_price"] = np.log(D.factor("pork", "수입단가(전체)")) + np.log(D.factor("all", "원/달러 환율(월평균)"))
    d["fx"] = np.log(D.factor("all", "원/달러 환율(월평균)"))
    d["feed"] = np.log(D.factor("pork", "생산자물가 양돈용 배합사료"))
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    s = s[s.key == "pork"]
    d = d.reindex(pd.period_range("2009-01", "2027-06", freq="M"))
    d["price"] = np.log(np.exp(s.x).groupby(pd.DatetimeIndex(s.date).to_period("M")).mean())
    h = pd.read_csv(D.W / "raw/kosis_r9/kosis_livestock_herd.csv")
    h = h[(h.c1 == "전국") & h.tbl_nm.str.contains("돼지")].sort_values("tbl_id", ascending=False).drop_duplicates(["period", "item"])
    q = h.pivot(index="period", columns="item", values="value").astype(float)
    q.index = [pd.Period(f"{str(x)[:4]}-{int(str(x)[4:]) * 3:02d}", "M") for x in q.index]  # 조사 기준 3·6·9·12월 1일
    d["pig0"], d["pig2"], d["sow"] = q["2개월미만"], q["2~4개월"], q["8개월이상:암컷"]
    d["wd"] = [workdays(m) for m in d.index]
    return d


def known_month(o: pd.Timestamp, name: str) -> pd.Period:
    """22일에 아는 마지막 달. 도축·수입은 지난달, 재고와 재고로 셈하는 소비는 두 달 전, 가축동향은 조사 뒤 55일."""
    m = o.to_period("M")
    return m - {"stock_dom": 2, "stock_imp": 2, "belly_dom": 2, "belly_imp": 2, "use": 2}.get(name, 1)


def norm(s: pd.Series, g: pd.Period, last: pd.Period, years: int = 5) -> float:
    v = [s.get(g - 12 * y, np.nan) for y in range(1, years + 1) if g - 12 * y <= last]
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def rows(name: str, d: pd.DataFrame, origins, per_day: bool = False) -> pd.DataFrame:
    """로그 값으로. per_day면 영업일로 나눠 배운 뒤 다시 곱한다."""
    y = np.log(d[name].clip(lower=1e-6)) - (np.log(d.wd) if per_day else 0)
    out = []
    margin = d.price - d.feed
    for o in origins:
        L, m = known_month(o, name), o.to_period("M")
        lag = m - 1
        rec = np.nanmean([y.get(L - j, np.nan) - norm(y, L - j, L - j - 1) for j in range(3)])
        yoy = np.nanmean([y.get(L - j, np.nan) - y.get(L - j - 12, np.nan) for j in range(3)])
        w = d.loc[:m - 1]
        mg = margin.loc[:m - 1].dropna()
        dv = lambda c, k, w=w, m=m: float(w[c].get(k, np.nan) - np.nanmean([w[c].get(k - 12 * a, np.nan) for a in (1, 2, 3)]))
        qs = [q for q in d.pig0.dropna().index if q.to_timestamp() + pd.Timedelta(days=55) <= o]
        q = qs[-1] if qs else None
        base = {"rec": rec, "yoy": yoy, "last1": y.get(L, np.nan) - norm(y, L, L - 1)}
        beh = {"margin": mg.iloc[-3:].mean() - mg.iloc[-36:].mean() if len(mg) > 24 else np.nan, "memory": mg.iloc[-12:].mean() - mg.iloc[-36:].mean() if len(mg) > 24 else np.nan, "loss": min(0.0, mg.iloc[-6:].mean() - mg.iloc[-36:].mean()) if len(mg) > 24 else np.nan,
               "price_dev": dv("price", lag), "price_mom": float(w.price.get(lag, np.nan) - w.price.get(lag - 3, np.nan)), "rel_imp": float(w.price.get(lag, np.nan) - w.imp_price.get(lag, np.nan)) - float(np.nanmean((w.price - w.imp_price).iloc[-36:])), "imp_cost": dv("imp_price", lag),
               "sd": np.log(d.stock_dom.get(m - 2, np.nan)) - np.log(norm(d.stock_dom, m - 2, m - 3)), "si": np.log(d.stock_imp.get(m - 2, np.nan)) - np.log(norm(d.stock_imp, m - 2, m - 3)),
               "imp_rec": np.log(d.imports.loc[m - 3:m - 1].mean()) - np.log(d.imports.loc[m - 15:m - 13].mean())}
        for c in ("pig0", "pig2", "sow"):
            beh[c] = np.log(d[c][q] / d[c].get(q - 12, np.nan)) if q is not None else np.nan
        for h in HORIZONS:
            g = m + h
            n, l1 = norm(y, g, L), y.get(g - 12, np.nan)
            f = np.log(d.wd.get(g, np.nan)) if per_day else 0.0
            out.append({"target": name, "origin": o, "h": h, "goal": str(g), "actual": y.get(g, np.nan) + f, "add": f, "n": n, "ly": l1 + f, "f_yoy": l1 + 0.7 * yoy + f, "norm": n + 0.7 * rec + f, "known": g.end_time.normalize() + pd.Timedelta(days=60 if "stock" in name or "belly" in name or name == "use" else 20), "ly_n": l1 - n, **base, **beh})
    return pd.DataFrame(out)


AR = ["rec", "yoy", "last1", "ly_n"]
BEH = {"kill": ["pig0", "pig2", "sow", "margin", "memory", "loss", "price_mom"], "imports": ["rel_imp", "imp_cost", "si", "price_dev", "sow"], "stock_dom": ["price_dev", "price_mom", "sd", "pig2", "si"], "stock_imp": ["rel_imp", "imp_rec", "si", "price_dev"],
       "belly_dom": ["price_dev", "price_mom", "sd", "si"], "belly_imp": ["rel_imp", "imp_rec", "si", "price_dev"], "use": ["pig0", "pig2", "imp_rec", "si", "sd", "price_dev"],
       "onion_imports": ["price_dev", "price_mom", "rel_imp", "q_old", "q_new"]}


def ridge(X, y, Z, a=0.3):
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
    x, z = np.nan_to_num((X - mu) / sd), np.clip(np.nan_to_num((Z - mu) / sd), -3, 3)
    c = np.median(y) * len(y) / (len(y) + 24)
    w = np.linalg.solve(x.T @ x + a * len(x) * np.eye(x.shape[1]), x.T @ (y - c))
    return c + z @ w


def walk(t: pd.DataFrame, first=2014) -> pd.DataFrame:
    t = t.copy()
    beh = BEH[t.target.iat[0]]
    base = t.n
    for n, cols in {"ar": AR, "beh": AR + beh, "beh_nomem": AR + [c for c in beh if c not in ("memory", "loss")], "beh_only": beh}.items():
        t[n] = np.nan
        for (h, yy), i in t.groupby(["h", t.origin.dt.year]).groups.items():
            a = t[(t.h == h) & (t.known < pd.Timestamp(yy, 1, 1)) & t.actual.notna() & t.n.notna()]
            if yy < first or len(a) < 30:
                continue
            t.loc[i, n] = base[i] + t.loc[i, "add"] + ridge(a[cols].to_numpy(float), (a.actual - a["add"] - a.n).to_numpy(float), t.loc[i, cols].to_numpy(float))
    t["mix"] = t[["ar", "beh", "norm", "f_yoy"]].mean(axis=1)
    return t


@lru_cache
def onion_base() -> pd.DataFrame:
    import onionfc11 as F

    im = D.factor_known("onion", "수입량(신선)").value
    d = pd.DataFrame({"onion_imports": im + 50}).reindex(pd.period_range("2009-01", "2027-06", freq="M"))  # 톤. 0에 가까운 달이 있어 50톤을 더한다
    d["price"] = F.month_price()
    d["imp_price"] = np.log(D.factor("onion", "수입단가(신선)")) + np.log(D.factor("all", "원/달러 환율(월평균)"))
    d["feed"] = 0.0
    for c in ("stock_dom", "stock_imp", "pig0", "pig2", "sow"):
        d[c] = np.nan
    d["imports"], d["wd"] = d.onion_imports, 20
    return d


def all_rows(until: str) -> pd.DataFrame:
    last = pd.Period(until, "M")
    org = [pd.Timestamp(m.year, m.month, 22) for m in pd.period_range("2011-06", last, freq="M")]
    d = pork_base().copy()
    d["use"] = d.kill * 0.0565 + d.imports - d.stock_dom.diff() - d.stock_imp.diff()  # 겉보기 소비(톤): 마리당 정육 56.5kg(가정) + 수입 - 재고 증가
    out = [walk(rows("kill", d, org, True))]
    for n in ("imports", "stock_dom", "stock_imp", "belly_dom", "belly_imp", "use"):
        out.append(walk(rows(n, d, org)))
    import onionfc11 as F

    o = rows("onion_imports", onion_base(), org)
    q = {x: (np.nan_to_num(F.supply(F.crop_of(x), x)[0]), np.nan_to_num(F.supply(F.crop_of(x) + 1, x)[0])) for x in org}
    o["q_old"], o["q_new"] = o.origin.map(lambda x: q[x][0]), o.origin.map(lambda x: q[x][1])
    out.append(walk(o))
    r = pd.concat(out, ignore_index=True)
    return r[r.goal <= until]


REFS, MODELS = ["ly", "f_yoy", "norm", "ar"], ["beh", "beh_nomem", "beh_only", "mix"]


def score(r: pd.DataFrame, lo="2015-01", hi="2021-12") -> pd.DataFrame:
    z = r[(r.goal >= lo) & (r.goal <= hi)].dropna(subset=["actual", *REFS, "beh"])
    out = []
    for (t, h), g in z.groupby(["target", "h"]):
        e = {c: float((np.abs(np.expm1(g[c] - g.actual)) * 100).mean()) for c in REFS + MODELS}
        b = min(REFS, key=e.get)
        up = lambda c, g=g: np.sign(g[c] - g.ly)
        out.append({"target": t, "h": h, "n": len(g), "best_ref": b, **e, "gain_pct": (1 - e["beh"] / e[b]) * 100, "mix_gain_pct": (1 - e["mix"] / e[b]) * 100, "dir_hit": (up("beh") == np.sign(g.actual - g.ly)).mean() * 100})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2021-12")
    ap.add_argument("--lo", default="2015-01")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = all_rows(a.until)
    s = score(r, a.lo, a.until)
    r.to_parquet(D.W / f"r11/{a.out}_pred.parquet")
    s.to_csv(D.W / f"r11/{a.out}.csv", index=False)
    print(s.round(2).to_string())
