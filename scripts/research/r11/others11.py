"""다른 품목(통마늘은 정산 자료가 짧아 깐마늘로 대신, 사과, 배, 한우)과 품목 간 대체: 10차 예측에 새 자료(B)·행동 식(C)·대체 품목(S)을 더했을 때.

    python scripts/research/r11/others11.py --until 2021-12 --out others_dev

B  생산량의 평년 대비(통계청, 알려진 날 뒤만), 수입량의 평년 대비
C  농가의 지난 가격 반응(거미집: 지난해 값이 높으면 면적·입식 증가), 수입업체의 상대가격 반응, 손실 기억
S  대체 품목 묶음의 최근 가격이 평년과 벌어진 정도(자기 품목 빼고)
F  A의 반 + (B, C, S 평균)의 반
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
from resid11 import score, walk

SUB = {"onion": ["daepa", "jjokpa", "clove"], "clove": ["onion", "daepa", "jjokpa"], "apple": ["pear", "grape", "citrus", "peach", "persimmon", "watermelon"], "pear": ["apple", "grape", "citrus", "peach", "persimmon", "watermelon"], "beef": ["pork"], "pork": ["beef"],
       "baechu": ["radish", "yangbaechu"], "radish": ["baechu", "yangbaechu"], "yangbaechu": ["baechu", "radish"], "daepa": ["onion", "jjokpa"], "jjokpa": ["onion", "daepa"], "potato": ["sweetpotato"], "sweetpotato": ["potato"],
       "cucumber_dadagi": ["aehobak", "pepper_green", "eggplant"], "aehobak": ["cucumber_dadagi", "pepper_green", "eggplant"], "pepper_green": ["cucumber_dadagi", "aehobak", "eggplant"], "eggplant": ["cucumber_dadagi", "aehobak", "pepper_green"], "tomato": ["cherry"], "cherry": ["tomato"],
       "lettuce_red": ["spinach", "lettuce_green"], "spinach": ["lettuce_red"], "strawberry": ["citrus"], "citrus": ["strawberry", "apple", "pear"], "grape": ["peach", "apple", "pear"], "peach": ["grape", "watermelon"], "watermelon": ["chamoe", "peach"], "chamoe": ["watermelon"]}
AREA = {"clove": "garlic", "apple": "apple", "pear": "pear"}
CONSUMER = {"beef": ["소비자물가 닭고기", "소비자물가 달걀"], "pork": ["소비자물가 닭고기", "소비자물가 달걀"]}


@lru_cache
def daily() -> pd.DataFrame:
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"])
    return s.pivot_table(index="date", columns="key", values="x").sort_index()


@lru_cache
def dev() -> pd.DataFrame:
    """30일 평균 로그 가격의 평년(앞선 다섯 해 같은 때 평균) 대비. 그날까지의 값만 쓴다."""
    x = daily().rolling("30D", min_periods=5).mean()
    x = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=10)
    n = pd.concat([x.shift(365 * y, freq="D") for y in range(1, 6)]).groupby(level=0).mean().reindex(x.index)
    return (x - n)


@lru_cache
def crop(item: str) -> pd.Series:
    d = D.production(AREA[item])
    d = d.assign(y=d.PRD_DE.astype(str).str[:4].astype(int), v=pd.to_numeric(d.DT, errors="coerce"))
    d = d[d.ITM_NM.str.contains("생산량")]
    d = d[d.ITM_NM == d.ITM_NM.iloc[0]] if d.ITM_NM.nunique() > 1 else d
    return np.log(d.groupby("y").v.max())


def feats(item: str, o: pd.Timestamp) -> dict:
    x, f = dev(), {}
    at = lambda k, d: float(x[k].asof(d)) if k in x and d >= x.index[0] else np.nan
    f["own"] = at(item, o)
    f["own_lag"] = at(item, o - pd.Timedelta(days=365))
    f["loss"] = min(0.0, np.nan_to_num(f["own_lag"]))
    f["sub"] = float(np.nanmean([at(k, o) for k in SUB[item]])) if item in SUB else 0.0
    f["sub_rel"] = f["own"] - f["sub"]
    f["sub_mom"] = f["sub"] - float(np.nanmean([at(k, o - pd.Timedelta(days=60)) for k in SUB[item]]))
    if item in AREA:
        q = crop(item)
        y = o.year if o >= pd.Timestamp(o.year, 7 if item == "clove" else 12, 28) else o.year - 1  # 마늘 7월 하순, 과일 12월 하순에 안다고 본다
        y = min(y, q.index.max())
        f["q"] = float(q[y] - q.loc[y - 5:y - 1].mean()) if y - 5 in q.index else 0.0
    im = {"clove": ("garlic", "수입량(전체)", "수입단가(전체)"), "beef": ("beef", "수입량(전체)", "수입단가(전체)")}.get(item)
    if im:
        v = D.factor_known(im[0], im[1])
        v = np.log(v[v.known <= o].value.clip(lower=1))
        c = np.log(D.factor_known(im[0], im[2]).value) + np.log(D.factor("all", "원/달러 환율(월평균)"))
        c = c[c.index <= v.index[-1]]
        f["imp"] = float(v.iloc[-3:].mean() - np.nanmean([v.iloc[-3 - 12 * j:len(v) - 12 * j].mean() for j in (1, 2, 3)]))
        f["imp_rel"] = f["own"] - float(c.iloc[-1] - c.iloc[-37:-1].mean())
    return f


SETS = {"clove": (["q", "imp"], ["own_lag", "loss", "imp_rel"]), "apple": (["q"], ["own_lag", "loss"]), "pear": (["q"], ["own_lag", "loss"]), "beef": (["imp"], ["own_lag", "loss", "imp_rel"]), "onion": ([], []), "pork": ([], [])}
SUBS = ["sub", "sub_rel", "sub_mom"]
REF = {"onion": ("o10", "last", "last"), "clove": ("c10", "o10", "o10"), "apple": ("o10", "o10", "o10"), "pear": ("last", "last", "last"), "beef": ("o10", "o10", "o10"), "pork": ("o10", "last", "p10")}


def table(item: str, until: str) -> pd.DataFrame:
    o = D.old_pred()
    o = o[(o["item"] == item) & o.k.isin([1, 3, 6]) & (o.goal <= until) & (o.origin >= "2012-06")].copy()
    o["A"] = np.select([o.k == 1, o.k == 3], [o[REF[item][0]], o[REF[item][1]]], o[REF[item][2]])
    f = pd.DataFrame([{"origin": d, **feats(item, d - pd.Timedelta(days=1))} for d in sorted(o.origin.unique())]).fillna(0.0)
    return o[["item", "origin", "on", "k", "goal", "actual", "base", "A"]].merge(f, on="origin").sort_values(["k", "origin"]).reset_index(drop=True)


def run(item: str, until: str) -> pd.DataFrame:
    z = table(item, until)
    b, c = SETS[item]
    s = {"S": SUBS} | ({"B": b, "C": c, "BC": b + c} if b else {})
    q = walk(z.assign(D=np.nan, E=np.nan, B=np.nan, C=np.nan), 1.0, sets=s)
    q["F"] = 0.5 * q.A + 0.5 * q[[x for x in ("B", "C", "S") if x in s]].mean(axis=1)
    return q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2021-12")
    ap.add_argument("--lo", default="2016-01")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = pd.concat([run(i, a.until) for i in REF], ignore_index=True)
    r.to_parquet(D.W / f"r11/{a.out}_pred.parquet")
    q = r[(r.goal >= a.lo) & r.S.notna()]
    t = score(q, ["A", "base", "B", "C", "S", "BC", "F"], ["item", "k"])
    t.insert(0, "n", q.groupby(["item", "k"]).size())
    t.to_csv(D.W / f"r11/{a.out}.csv")
    print(t.to_string())
