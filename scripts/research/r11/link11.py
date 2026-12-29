"""품목 사이의 관계와 환율 → 수입 → 국내값의 시간 순서(서술, 표본 전체. 원인의 크기가 아니라 함께 움직인 정도).

    python scripts/research/r11/link11.py    # sub11.csv(대체), sub_use11.csv(소비 대체), fx11.csv(환율 사슬)

대체: 상대 품목의 '예상 밖 변화'(자기 과거와 계절을 뺀 주간 변화)가 1% 오른 뒤 0~8주 동안 내 품목 값이 움직인 몫.
  공통 충격 구별: 모든 품목의 그 주 평균 변화를 함께 넣고, 아무 관계 없는 품목 짝(무작위 짝)의 분포와 견준다.
환율: 원/달러가 10% 오른 뒤 0~12달의 수입 단가(원화), 수입량, 국내산·수입산 재고, 도매가 누적 변화(국지 투영, HAC).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import behav11 as H
import data11 as D
import others11 as X

PAIRS = [("pork", "beef"), ("beef", "pork"), ("onion", "daepa"), ("onion", "clove"), ("daepa", "onion"), ("clove", "onion"), ("daepa", "jjokpa"), ("baechu", "radish"), ("radish", "baechu"), ("baechu", "yangbaechu"), ("yangbaechu", "baechu"), ("apple", "pear"), ("pear", "apple"), ("apple", "citrus"), ("citrus", "apple"),
         ("grape", "peach"), ("peach", "grape"), ("apple", "grape"), ("potato", "sweetpotato"), ("sweetpotato", "potato"), ("cucumber_dadagi", "aehobak"), ("aehobak", "cucumber_dadagi"), ("eggplant", "aehobak"), ("aehobak", "eggplant"), ("pepper_green", "cucumber_dadagi"), ("tomato", "cherry"), ("cherry", "tomato"), ("lettuce_red", "spinach"), ("rice", "potato")]


def weekly() -> pd.DataFrame:
    w = X.daily().resample("W").mean()
    d = w.diff()
    k = d.index.isocalendar().week.to_numpy()
    sea = d.groupby(k).transform("mean")
    return (d - sea).clip(-0.6, 0.6)


def pair(d: pd.DataFrame, me: str, other: str, comm: pd.Series, split: bool = False):
    y, x, out = d[me], d[other], {}
    lag = pd.concat([y.shift(j) for j in (1, 2)] + [x.shift(j) for j in (1, 2)], axis=1)
    for h in (0, 1, 2, 4, 8):
        yy = y.rolling(h + 1).sum().shift(-h)
        cc = comm.drop(columns=[me, other], errors="ignore").mean(axis=1)
        parts = {"x": x} if not split else {"up": x.clip(lower=0), "dn": x.clip(upper=0)}
        z = pd.concat([yy.rename("y"), pd.DataFrame(parts), cc.rename("c"), lag.set_axis(["l1", "l2", "m1", "m2"], axis=1)], axis=1).dropna()
        if len(z) < 150:
            return None
        r = sm.OLS(z.y, sm.add_constant(z.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": h + 4})
        out[h] = r
    return out


def substitutes() -> pd.DataFrame:
    d = weekly()
    keys = [k for k in d if d[k].notna().sum() > 250]
    rng, null = np.random.default_rng(3), {h: [] for h in (0, 1, 2, 4, 8)}
    rel = {frozenset(p) for p in PAIRS} | {frozenset((a, b)) for a in X.SUB for b in X.SUB[a]}
    n = 0
    while n < 120:
        a, b = rng.choice(keys, 2, replace=False)
        if frozenset((a, b)) in rel or a.split("_")[0] == b.split("_")[0]:
            continue
        r = pair(d, a, b, d[keys])
        if r:
            for h in null:
                null[h].append(r[h].params.x)
            n += 1
    rows = []
    for a, b in PAIRS:
        r = pair(d, a, b, d[keys]) if a in d and b in d else None
        if r is None:
            continue
        s = pair(d, a, b, d[keys], True)
        rows.append({"item": a, "other": b, "weeks": int(r[0].nobs), **{f"after_{h}w": r[h].params.x for h in r}, "p_4w": r[4].pvalues.x, "null_share_4w": float(np.mean(np.array(null[4]) >= r[4].params.x)), "up_4w": s[4].params.up, "down_4w": s[4].params.dn, "p_asym_4w": float(s[4].t_test("up = dn").pvalue)})
    t = pd.DataFrame(rows)
    t["null_median_4w"], t["null_p95_4w"] = np.median(null[4]), np.quantile(null[4], 0.95)
    t["verdict"] = np.where((t.p_4w < 0.05) & (t.null_share_4w < 0.05), "함께 움직임(무관한 짝보다 큼)", np.where(t.null_share_4w < 0.05, "약함", "무관한 짝과 구별 안 됨"))
    return t


def consumption() -> pd.DataFrame:
    """겉보기 소비로 본 대체: 돼지 소비 ~ 한우값·닭값·수입 단가."""
    d = H.pork_base().copy()
    d["use"] = np.log(d.kill * 0.0565 + d.imports - d.stock_dom.diff() - d.stock_imp.ffill().diff().fillna(0))
    s = X.daily()
    m = np.log(np.exp(s[["pork", "beef"]]).groupby(s.index.to_period("M")).mean())
    cpi = np.log(D.factor("all", "소비자물가 닭고기"))
    tot = np.log(D.factor("all", "소비자물가 총지수"))
    z = pd.DataFrame({"y": d.use, "pork": m.pork - tot, "beef": m.beef - tot, "chicken": cpi - tot, "imp": d.imp_price - tot, "wd": np.log(d.wd)})
    z = z.diff(12).dropna()
    rows = []
    for lag in (0, 1, 2, 3):
        q = z.assign(**{c: z[c].shift(lag) for c in ("pork", "beef", "chicken", "imp")}).dropna()
        r = sm.OLS(q.y, sm.add_constant(q.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        rows += [{"what": "돼지고기 겉보기 소비", "price_of": {"pork": "돼지", "beef": "한우", "chicken": "닭고기(소비자물가)", "imp": "수입 돼지고기 단가"}[c], "lag_months": lag, "n": int(r.nobs), "elasticity": r.params[c], "low": r.conf_int(0.1).loc[c, 0], "high": r.conf_int(0.1).loc[c, 1], "p": r.pvalues[c]} for c in ("pork", "beef", "chicken", "imp")]
    im = z.assign(y=np.log(d.imports).diff(12), rel=(z.pork - z.imp)).dropna()
    for lag in (0, 1, 2, 3, 4, 6):
        q = pd.DataFrame({"y": im.y, "rel": im.rel.shift(lag)}).dropna()
        r = sm.OLS(q.y, sm.add_constant(q[["rel"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        rows.append({"what": "돼지고기 수입량", "price_of": "국내산 ÷ 수입산 값", "lag_months": lag, "n": int(r.nobs), "elasticity": r.params.rel, "low": r.conf_int(0.1).loc["rel", 0], "high": r.conf_int(0.1).loc["rel", 1], "p": r.pvalues.rel})
    return pd.DataFrame(rows)


def chain() -> pd.DataFrame:
    fx = np.log(D.factor("all", "원/달러 환율(월평균)"))
    d = H.pork_base()
    s = X.daily()
    m = np.log(np.exp(s).groupby(s.index.to_period("M")).mean())
    f = lambda i, n: np.log(D.factor(i, n).clip(lower=1))
    steps = {("pork", "수입 단가(달러)"): f("pork", "수입단가(전체)"), ("pork", "수입 단가(원화)"): f("pork", "수입단가(전체)") + fx, ("pork", "수입량"): f("pork", "수입량(전체)"), ("pork", "수입산 재고"): np.log(d.stock_imp), ("pork", "국내산 재고"): np.log(d.stock_dom), ("pork", "사료값"): d.feed, ("pork", "도매가"): m.pork, ("pork", "도축"): np.log(d.kill / d.wd),
             ("beef", "수입 단가(원화)"): f("beef", "수입단가(전체)") + fx, ("beef", "수입량"): f("beef", "수입량(전체)"), ("beef", "소비자물가 수입쇠고기"): f("beef", "소비자물가 수입쇠고기"), ("beef", "도매가"): m.beef,
             ("clove", "수입 단가(원화)"): f("garlic", "수입단가(전체)") + fx, ("clove", "수입량"): f("garlic", "수입량(전체)"), ("clove", "도매가"): m.clove, ("onion", "수입 단가(원화)"): f("onion", "수입단가(신선)") + fx, ("onion", "수입량"): np.log(D.factor("onion", "수입량(신선)") + 200), ("onion", "도매가"): m.onion}
    dfx, rows = fx.diff(), []
    for (item, name), y in steps.items():
        y = y.replace([np.inf, -np.inf], np.nan)
        dy = y.diff()
        sea = dy.groupby(dy.index.month).transform("mean")
        for h in (0, 1, 2, 3, 4, 6, 9, 12):
            z = pd.concat([(dy - sea).rolling(h + 1).sum().shift(-h).rename("y"), dfx.rename("x"), dfx.shift(1).rename("x1"), dfx.shift(2).rename("x2"), (dy - sea).shift(1).rename("y1"), (dy - sea).shift(2).rename("y2")], axis=1).dropna()
            z = z[z.index >= "2010-06"]
            if len(z) < 60:
                continue
            r = sm.OLS(z.y, sm.add_constant(z.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": h + 3})
            c = r.conf_int(0.1).loc["x"]
            rows.append({"item": item, "step": name, "months_after": h, "n": int(r.nobs), "change_for_fx_up10_pct": r.params.x * 10, "low": c[0] * 10, "high": c[1] * 10, "p": r.pvalues.x})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for n, f in (("sub11", substitutes), ("sub_use11", consumption), ("fx11", chain)):
        t = f()
        t.to_csv(D.W / f"r11/{n}.csv", index=False)
        print((t if n != "fx11" else t.pivot(index=["item", "step"], columns="months_after", values="change_for_fx_up10_pct")).round(2).to_string())
        if n == "fx11":
            print(t[t.p < 0.1].round(3).to_string())
