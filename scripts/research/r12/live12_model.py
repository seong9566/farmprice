"""한우·돼지 전용 모델(liv12). 축평원 일별 경락가의 시장별·등급별 칸을 처음 특징으로 쓴다.

    python scripts/research/r12/live12_model.py --item pork [--plain]     # r12/liv_<item>[_plain].parquet

자료: 옛 구간("전체" 구분, 2015-01~)은 변화율로만 배우는 데 쓰고, 새 구간(돼지 탕박 2019-07~, 한우 거세 2023-01~)에서 예측하고 채점한다.
달마다 1일에 그날까지 정답이 확정된 줄로 다시 배운다. LightGBM(L1)과 릿지를 반씩 섞는다.
--plain: 시장·등급 칸을 뺀 같은 모델(가설 H3의 비교 대상).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
from common12 import OUT, RAW
from sklearn.linear_model import Ridge

sys.path[:0] = [str(Path(__file__).parents[1] / n) for n in ("r3", "r2")]
import livestock_r3 as L3

warnings.filterwarnings("ignore")
T = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "a7": 7, "a30": 30, "m0": 0, "m1": 30}
FROM = {"pork": "2019-10-01", "beef": "2023-04-01"}
GR = {"pork": ["1+", "1", "2"], "beef": ["1++", "1+", "1", "2", "3"]}
OFF = holidays.KR(years=range(2014, 2029))
FEST = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d, n in holidays.country_holidays("KR", years=range(2014, 2029), language="ko").items() if n in ("설날", "추석")))


def wide(folder: Path, item: str) -> pd.DataFrame:
    """날짜별: price, heads, 등급 비율·등급 간 차이, 시장별 가격의 엇갈림, 큰 시장 두 곳의 전국 대비 차이."""
    d = L3.raw(folder)
    s = L3.series(d, item)
    amt, cnt = ("c_1101eTotAmt", "c_1101eTotCnt") if item == "pork" else ("CTotAmt", "CTotCnt")
    num = lambda g, c: pd.to_numeric(d[d.gradeNm == g].set_index("date")[c], errors="coerce")
    o = s[["price", "heads"]].copy()
    for g in GR[item]:
        o[f"share_{g}"] = num(g, cnt).reindex(o.index).fillna(0) / o.heads
        o[f"gap_{g}"] = np.log(num(g, amt).where(lambda v: v > 0)).reindex(o.index) - o.price
    e = d[d.gradeNm == "등외제외"].set_index("date")
    mk = [c[:-3] for c in d.columns if c.startswith("c_") and c.endswith("Amt") and "Tot" not in c and c != "c_1101Amt" or (item == "beef" and c == "c_1101Amt")]
    P = pd.DataFrame({m: pd.to_numeric(e[m + "Amt"], errors="coerce") for m in dict.fromkeys(mk)}).reindex(o.index)
    N = pd.DataFrame({m: pd.to_numeric(e[m + "Cnt"], errors="coerce") for m in dict.fromkeys(mk)}).reindex(o.index).fillna(0)
    lp = np.log(P.where((P > 0) & (N >= 5))).sub(o.price, axis=0)
    w = N.where(lp.notna(), 0)
    o["mk_spread"] = np.sqrt((lp.fillna(0) ** 2 * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan))
    o["mk_n"] = (w > 0).sum(axis=1)
    big = N.rolling(250, min_periods=30).mean().shift(1)
    r = big.rank(axis=1, ascending=False)
    for k in (1, 2):
        o[f"mk_big{k}"] = lp.where(r == k).mean(axis=1)
    o["mk_top_share"] = N.max(axis=1) / N.sum(axis=1).replace(0, np.nan)
    fixed = lp.sub(lp.rolling(120, min_periods=20).mean().shift(1))        # 시장마다 평소 차이를 뺀 오늘의 튐
    ch = np.log(P.where(N >= 5)).ffill(limit=5).diff()
    o["mk_median_move"] = ch.median(axis=1)
    o["mk_surprise"] = (fixed * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
    # 구성 효과를 뺀 가격 변화: 시장·등급 비율이 그대로였다면 얼마나 움직였나
    gp = pd.DataFrame({g: np.log(num(g, amt).where(lambda v: v > 0)) for g in GR[item]}).reindex(o.index).ffill(limit=5)
    sh = pd.DataFrame({g: o[f"share_{g}"] for g in GR[item]}).rolling(60, min_periods=10).mean().shift(1)
    o["pure"] = (gp * sh).sum(axis=1) / sh.sum(axis=1).replace(0, np.nan) - o.price
    return o


def features(o: pd.DataFrame, item: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    x = L3.features(o.assign(top_share=o[f"share_{GR[item][0]}"]), None)
    day = o.index
    nx = FEST[np.minimum(FEST.searchsorted(day), len(FEST) - 1)]
    pv = FEST[np.maximum(FEST.searchsorted(day, side="right") - 1, 0)]
    x["fest_next"], x["fest_past"] = np.clip((nx - day).days, 0, 60), np.clip((day - pv).days, 0, 60)
    bd = pd.bdate_range("2014-01-01", "2028-12-31")
    bd = bd[[d.date() not in OFF for d in bd]]
    n = lambda a, b: bd.searchsorted(b, side="right") - bd.searchsorted(a, side="right")
    end, nend = day + pd.offsets.MonthEnd(0), day + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
    x["wd30"], x["wd_left"], x["wd_next"] = n(day, day + pd.Timedelta(days=30)), n(day, end), n(end, nend)
    ma = np.log(np.exp(o.price).rolling("7D").mean())
    x["yoy"] = ma.to_numpy() - ma.reindex(ma.index.union(day - pd.Timedelta(days=364))).ffill(limit=8).reindex(day - pd.Timedelta(days=364)).to_numpy()
    base = [c for c in x if c not in ("holiday21", "workdays", "workdays_left", "grade")]
    new = []
    for c in o.columns:
        if c in ("price", "heads"):
            continue
        r7, r60 = o[c].rolling("7D").mean(), o[c].rolling("60D").mean()
        x[c + "_7v60"] = r7 - r60
        new.append(c + "_7v60")
    for c in ("mk_spread", "mk_surprise", "mk_median_move", "pure"):
        x[c + "_now"] = o[c]
        new.append(c + "_now")
    return x, base, new


def goals(p: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """대상별 정답(로그)과 확정되는 날. 하루짜리는 목표일부터 사흘 안의 첫 거래일."""
    day, lv = p.index, np.exp(p)
    y, k = pd.DataFrame(index=day), pd.DataFrame(index=day)
    m = lv.groupby(day.to_period("M")).agg(["mean", "size"])
    mean = np.log(m["mean"].where(m["size"] >= 10))
    mean[mean.index >= day[-1].to_period("M")] = np.nan
    cum = np.r_[0, lv.cumsum()]
    for t, h in T.items():
        if t[0] == "d":
            i = day.searchsorted(day + pd.Timedelta(days=h))
            j = np.minimum(i, len(day) - 1)
            ok = (i < len(day)) & ((day[j] - day - pd.Timedelta(days=h)).days <= 3)
            y[t], k[t] = np.where(ok, p.to_numpy()[j], np.nan), day + pd.Timedelta(days=h + 4)
        elif t[0] == "a":
            a, b = day.searchsorted(day, side="right"), day.searchsorted(day + pd.Timedelta(days=h), side="right")
            ok = (b - a >= (3 if h == 7 else 15)) & (day + pd.Timedelta(days=h) <= day[-1])
            y[t], k[t] = np.where(ok, np.log((cum[b] - cum[a]) / np.maximum(b - a, 1)), np.nan), day + pd.Timedelta(days=h + 1)
        else:
            g = day.to_period("M") + int(t[1])
            y[t], k[t] = mean.reindex(g).to_numpy(), (g + 1).to_timestamp() + pd.Timedelta(days=1)
    return y, k


PAR = dict(objective="l1", n_estimators=350, learning_rate=0.03, num_leaves=15, min_child_samples=40, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, reg_lambda=5.0, verbose=-1, num_threads=1, random_state=12)


def run(item: str, plain: bool, targets=tuple(T)) -> pd.DataFrame:
    old, new = wide(RAW / "ekape_auction" / item, item), wide(RAW / "ekape_auction_recent" / item, item)
    old = old[old.index < new.index[0]]
    (xo, base, extra), (xn, _, _) = features(old, item), features(new, item)
    cols = base if plain else base + extra
    yo, _ = goals(old.price)
    yn, kn = goals(new.price)
    out = []
    test = new.index[new.index >= FROM[item]]
    for t in targets:
        a0 = yo[t] - old.price
        a1 = yn[t] - new.price
        for m in pd.period_range(test[0], test[-1], freq="M"):
            start = m.to_timestamp()
            te = (new.index.to_period("M") == m) & (new.index >= FROM[item])
            if not te.any():
                continue
            i0, i1 = a0.notna().to_numpy(), (a1.notna() & (kn[t] <= start)).to_numpy()
            X, y = pd.concat([xo.loc[i0, cols], xn.loc[i1, cols]]), np.r_[a0[i0], a1[i1]]
            w = np.r_[np.full(i0.sum(), 0.6), np.ones(i1.sum())]
            Z = xn.loc[te, cols]
            g = lgb.LGBMRegressor(**PAR).fit(X, y, sample_weight=w).predict(Z)
            mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
            z = lambda q: ((q - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
            lo, hi = np.quantile(y, [0.01, 0.99])
            r = Ridge(alpha=300.0).fit(z(X), np.clip(y, lo, hi), sample_weight=w).predict(z(Z))
            out.append(pd.DataFrame({"key": item, "date": new.index[te], "target": t, "now": new.price[te].to_numpy(), "y": yn[t][te].to_numpy(), "tree": g, "ridge": r}))
    d = pd.concat(out, ignore_index=True)
    d["liv12"] = (d.tree + d.ridge) / 2 + d.now
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", choices=("beef", "pork"), required=True)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--targets", nargs="*", default=list(T))
    a = ap.parse_args()
    d = run(a.item, a.plain, tuple(a.targets))
    n = f"liv_{a.item}{'_plain' if a.plain else ''}"
    d.to_parquet(OUT / f"{n}{'' if len(a.targets) == len(T) else '_' + a.targets[0]}.parquet")
    print(n, d.shape, d.y.notna().groupby(d.target).sum().to_dict())
