"""참여자 행동을 가격과 따로 예측하고 채점한다(H5).

    python scripts/research/r12/behav12.py --part ship     # 농가·산지: 경매 출하 마릿수(한우·돼지), 가락 반입량(31개 품목), 앞으로 7·30일 합
    python scripts/research/r12/behav12.py --part margin   # 소매상: 소매가 ÷ 도매가의 앞으로 30일 평균(양파·깐마늘·돼지 부위·한우 부위)
    python scripts/research/r12/behav12.py --part month    # 도축·수입(수입업체)·재고(유통업체)·겉보기 소비: 11차 행동식 + 12차 결합
    python scripts/research/r12/behav12.py --part score    # behav12.csv

단순 기준 넷: last(최근 7일의 영업일당 양 × 앞의 영업일), avg(최근 30일), ly(전년 같은 때 × 최근 전년 대비), norm(평년 모양 × 최근 수준).
qty12   양만 쓰는 모델. 최근 흐름, 계절, 명절, 영업일
beh12   qty12의 재료에 참여자를 움직이는 값(가격이 오르내린 정도, 90일 평균·전년 대비, 손실 상태, 대체 품목, 마진)을 더한 모델 -> 둘의 차이가 '행동 반응'의 몫
달마다(축산·마진) 또는 해마다(가락) 1일에 그때까지 정답이 나온 줄만 배운다.
"""

from __future__ import annotations

import argparse
import gzip
import json
import warnings
from pathlib import Path

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
from common12 import HEAD, OUT, RAW, W, ape, boot
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
KR = holidays.country_holidays("KR", years=range(2009, 2029), language="ko")
FEST = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d, n in KR.items() if n in ("설날", "추석")))
PAR = dict(objective="l1", n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=60, colsample_bytree=0.6, subsample=0.7, subsample_freq=1, reg_lambda=5.0, verbose=-1, num_threads=1, random_state=12)


def cal(days: pd.DatetimeIndex, sat: bool) -> pd.Series:
    """장이 서는 날의 달력(일요일·공휴일 제외, 축산은 토요일도 제외). 미래에도 미리 아는 값이다."""
    ok = [(d.dayofweek < (6 if sat else 5)) and d.date() not in KR for d in days]
    return pd.Series(np.array(ok, float), days)


def table(q: pd.Series, p: pd.Series, sat: bool, other: pd.Series | None = None) -> pd.DataFrame:
    """q: 날짜별 양, p: 날짜별 로그 가격. 모두 그날까지의 값으로 특징을, 다음 날부터의 합으로 정답을 만든다."""
    full = pd.date_range(q.index[0], q.index[-1])
    Q = q.reindex(full).fillna(0.0)
    long = pd.date_range(full[0], full[-1] + pd.Timedelta(days=40))
    B = cal(long, sat)
    cb, cq = B.cumsum(), Q.cumsum()
    P = p.reindex(full).ffill(limit=10)
    f = pd.DataFrame(index=full)
    per = lambda n: Q.rolling(n, min_periods=n).sum() / B.reindex(full).rolling(n, min_periods=n).sum().replace(0, np.nan)
    r7, r30, r90 = per(7), per(30), per(90)
    f["r7"], f["r30"], f["r90"] = np.log(r7.where(r7 > 0)), np.log(r30.where(r30 > 0)), np.log(r90.where(r90 > 0))
    f["trend"], f["trend30"] = f.r7 - f.r30, f.r30 - f.r90
    for h in (7, 30):
        n = pd.Series(cb.reindex(full + pd.Timedelta(days=h)).to_numpy() - cb.reindex(full).to_numpy(), full)
        s = pd.Series(cq.reindex(full + pd.Timedelta(days=h)).to_numpy() - cq.to_numpy(), full)
        f[f"open{h}"], f[f"y{h}"] = n, np.log((s / n.replace(0, np.nan)).where(s > 0))   # 영업일당 양의 로그
        ly, base = f[f"y{h}"].shift(364), f.r30.shift(364)
        f[f"ly{h}"] = ly - base                                                            # 전년 같은 때 앞으로의 변화(364일 전이라 이미 끝난 값)
        f[f"nm{h}"] = pd.concat([f[f"y{h}"].shift(364 * j) - f.r30.shift(364 * j) for j in (1, 2, 3)], axis=1).mean(axis=1)
        nx = FEST[np.minimum(FEST.searchsorted(full + pd.Timedelta(days=1)), len(FEST) - 1)]
        f[f"fest{h}"] = np.where((nx - full).days <= h + 7, (nx - full).days, 60)
    f["yoy"] = f.r30 - f.r30.shift(364)
    pv = FEST[np.maximum(FEST.searchsorted(full, side="right") - 1, 0)]
    f["past"] = np.clip((full - pv).days, 0, 30)
    t = 2 * np.pi * full.dayofyear / 365.25
    f["sin"], f["cos"], f["sin2"], f["cos2"] = np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)
    f["dow"], f["dom"] = full.dayofweek, full.day
    ma = P.rolling(7, min_periods=2).mean()
    f["p7"], f["p30"] = ma - ma.shift(7), ma - ma.shift(30)
    f["p90"] = ma - P.rolling(90, min_periods=30).mean()
    f["pyoy"] = ma - ma.shift(364)
    f["ploss"] = np.minimum(0, ma - P.rolling(364, min_periods=200).mean())
    f["pup"], f["pvol"] = np.maximum(f.p30, 0), P.diff().rolling(30, min_periods=15).std()
    if other is not None:
        o = other.reindex(full).ffill(limit=10).rolling(7, min_periods=2).mean()
        f["rel"], f["rel30"] = ma - o, (ma - o) - (ma - o).shift(30)
    f["open_today"] = (Q > 0).to_numpy()
    return f


QTY = ["trend", "trend30", "yoy", "past", "sin", "cos", "sin2", "cos2", "dow", "dom"]
BEH = ["p7", "p30", "p90", "pyoy", "ploss", "pup", "pvol", "rel", "rel30"]


def learn(X, y, Z, w=None):
    g = lgb.LGBMRegressor(**PAR).fit(X, y, sample_weight=w).predict(Z)
    mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
    z = lambda q: ((q - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
    lo, hi = np.quantile(y, [0.01, 0.99])
    return (g + Ridge(alpha=100.0).fit(z(X), np.clip(y, lo, hi), sample_weight=w).predict(z(Z))) / 2


def walk(f: pd.DataFrame, h: int, first: str, step: str) -> pd.DataFrame:
    """f: 여러 품목을 쌓은 표(key, date 열). 정답은 최근 30일 영업일당 양 대비 로그 변화."""
    d = f[f.open_today & f.r30.notna()].copy()
    d["t"] = d[f"y{h}"] - d.r30
    q = [*QTY, f"open{h}", f"fest{h}", f"ly{h}", f"nm{h}"]
    b = [c for c in BEH if c in d and d[c].notna().mean() > 0.3]
    if d.key.nunique() > 1:
        d["kid"] = d.key.astype("category").cat.codes
        q.append("kid")
    sc = d.groupby("key").t.transform(lambda s: s[s.index < s.index[len(s) // 3]].abs().mean()).clip(lower=0.02) if False else 1.0
    out = []
    for s in pd.date_range(first, d.date.max(), freq=step):
        e = s + pd.tseries.frequencies.to_offset(step)
        a = d[(d.date + pd.Timedelta(days=h + 1) < s) & d.t.notna()]
        z = d[(d.date >= s) & (d.date < e)]
        if len(a) < 300 or z.empty:
            continue
        if len(a) > 40000:
            a = a.iloc[::len(a) // 40000 + 1]
        r = z[["key", "date", "r30"]].assign(h=h, y=z[f"y{h}"], open=z[f"open{h}"], qty12=learn(a[q], a.t, z[q]) + z.r30, beh12=learn(a[q + b], a.t, z[q + b]) + z.r30)
        r["last"], r["avg"], r["ly"], r["norm"] = z.r7, z.r30, z.r30 + z[f"ly{h}"], z.r30 + z[f"nm{h}"]
        out.append(r)
    return pd.concat(out, ignore_index=True)


def lines(p: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(p.glob("*.jsonl*")):
        with (gzip.open if f.suffix == ".gz" else open)(f, "rt") as fh:
            rows += [json.loads(x) for x in fh]
    return pd.DataFrame(rows)


def ship() -> None:
    from live12_model import wide

    out = []
    px = {}
    for i in ("beef", "pork"):
        px[i] = wide(RAW / "ekape_auction_recent" / i, i)
    for i, o in (("beef", "pork"), ("pork", "beef")):
        t = table(px[i].heads, px[i].price, False, px[o].price).assign(key=i)
        t["date"] = t.index
        for h in (7, 30):
            out.append(walk(t.reset_index(drop=True), h, "2022-01-01" if i == "pork" else "2024-04-01", "MS").assign(actor="농가(경매 출하)"))
    v = pd.read_parquet(W / "r9/volume9.parquet")
    f = []
    for k, g in v.groupby("key"):
        g = g.set_index("date").sort_index()
        if (g.kg > 0).mean() < 0.3:
            continue
        p = np.log((g.amount / g.kg).where((g.kg > 0) & (g.amount > 0)))
        t = table(g.kg, p, True).assign(key=k)
        t["date"] = t.index
        t["share"] = (t.r30 - t.r30.rolling(730, min_periods=300).max())
        f.append(t[(t.share > np.log(0.05)) | t.share.isna()])                          # 제철이 아니어서 최대의 5%도 안 되는 날은 뺀다
    f = pd.concat(f, ignore_index=True)
    for h in (7, 30):
        out.append(walk(f, h, "2020-01-01", "YS").assign(actor="산지(가락 반입)"))
    pd.concat(out, ignore_index=True).to_parquet(OUT / "behav_ship.parquet")


def margin() -> None:
    """소매상의 값 매기기: 앞으로 30일 평균 소매가(로그)를 맞힌다. 기준은 '지금 소매가 그대로'."""
    S = pd.read_parquet(W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"]).pivot_table(index="date", columns="key", values="x")
    spec = [("onion", "245", None, "onion", "양파"), ("garlic", None, None, "clove", "깐마늘"), ("pork", "4304", "삼겹살", "pork", "삼겹살"), ("pork", "4304", "목심", "pork", "목심"), ("pork", "4304", "앞다리", "pork", "앞다리"), ("pork", "4304", "갈비", "pork", "갈비"), ("beef", "4301", "등심", "beef", "한우 등심"), ("beef", "4301", "양지", "beef", "한우 양지"), ("beef", "4301", "안심", "beef", "한우 안심"), ("beef", "4301", "설도", "beef", "한우 설도")]
    rows, cache = [], {}
    for it, cd, vr, ws, name in spec:
        if it not in cache:
            cache[it] = lines(RAW / "retail_price" / it)
        d = cache[it]
        d = d[(d.se_nm == "소매") & (d.item_cd.astype(str) == cd if cd else d.item_nm.str.contains("깐마늘|마늘"))]
        d = d[d.vrty_nm.str.contains("깐마늘") & ~d.vrty_nm.str.contains("수입")] if it == "garlic" else d[d.vrty_nm.str.contains(vr)] if vr else d
        if it == "beef":
            d = d[d.grd_nm.str.startswith("1등급")]
        if it in ("onion", "garlic"):
            d = d[d.grd_nm == "상품"]
        col = "exmn_dd_cnvs_prc" if it in ("onion", "garlic") else "exmn_dd_prc"      # 축산의 환산가격 칸은 원자료가 잘못돼 있다(부위가 달라도 같은 값). 100g 조사가격을 쓴다
        d = d.assign(v=pd.to_numeric(d[col], errors="coerce"), date=pd.to_datetime(d.exmn_ymd))
        d = d[d.v > 0].drop_duplicates(["date", "sgg_cd", "mrkt_cd", "vrty_cd", "grd_cd"], keep="last")
        d["lv"] = np.log(d.v)
        s = d.groupby("date").lv.median()
        w = S[ws].dropna()
        full = pd.date_range(max(s.index[0], w.index[0]), s.index[-1])
        s, w = s.reindex(full).ffill(limit=10), w.reindex(full).ffill(limit=10)
        x = pd.DataFrame({"key": name, "date": full, "r": s.rolling(7, min_periods=2).mean().to_numpy()})
        w7 = w.rolling(7, min_periods=2).mean()
        sf = np.exp(s[::-1]).rolling(30, min_periods=20).mean()[::-1].shift(-1)
        x["y"] = np.log(sf).to_numpy()
        x.loc[x.index[-30:], "y"] = np.nan
        x["fwd"] = np.log(np.exp(w[::-1]).rolling(30, min_periods=20).mean()[::-1].shift(-1)).to_numpy()                      # 마진 채점에만 쓰는 뒤 30일 도매가(특징이 아니다)
        for n in (7, 30, 60):
            x[f"w{n}"], x[f"s{n}"] = (w7 - w7.shift(n)).to_numpy(), (s - s.shift(n)).to_numpy()
        gap = pd.Series(x.r.to_numpy() - w7.to_numpy(), full)
        x["gap90"], x["gap365"] = (gap - gap.rolling(90, min_periods=40).mean()).to_numpy(), (gap - gap.rolling(365, min_periods=150).mean()).to_numpy()
        x["wup"], x["wdn"] = np.maximum(x.w30, 0), np.minimum(x.w30, 0)
        x["ly"] = pd.Series(x.y - x.r).shift(364).to_numpy()
        t = 2 * np.pi * full.dayofyear / 365.25
        x["sin"], x["cos"] = np.sin(t), np.cos(t)
        nx = FEST[np.minimum(FEST.searchsorted(full + pd.Timedelta(days=1)), len(FEST) - 1)]
        x["fest"] = np.clip((nx - full).days, 0, 60)
        rows.append(x[s.index.dayofweek < 5] if False else x)
    f = pd.concat(rows, ignore_index=True)
    f = f[f.date.dt.dayofweek < 5].dropna(subset=["r"])
    f[["key", "date", "r", "y", "s30", "w7", "w30", "gap90", "ly", "fest"]].to_parquet(OUT / "bench_retail.parquet")
    f["kid"] = f.key.astype("category").cat.codes
    q = ["s7", "s30", "s60", "ly", "sin", "cos", "fest", "kid"]
    b = ["w7", "w30", "w60", "gap90", "gap365", "wup", "wdn"]
    out = []
    for s in pd.date_range("2016-01-01", f.date.max(), freq="YS"):
        a, z = f[(f.date + pd.Timedelta(days=32) < s) & f.y.notna()], f[f.date.dt.year == s.year]
        if len(a) < 500:
            continue
        r = z[["key", "date", "y"]].assign(h=30, actor="소매상(소매가격)", last=z.r, ly=z.r + z.ly, back=z.r - 0.25 * z.gap90, fwd=z["fwd"], qty12=learn(a[q], a.y - a.r, z[q]) + z.r, beh12=learn(a[q + b], a.y - a.r, z[q + b]) + z.r)
        out.append(r)
    pd.concat(out, ignore_index=True).to_parquet(OUT / "behav_margin.parquet")


def month() -> None:
    """11차의 행동식(ar, beh, mix)과 계절 기준을 다시 섞는다: 앞 해들의 성적으로 무게를 준 결합."""
    b = pd.read_parquet(W / "r11/behav_head_pred.parquet")
    b = b[b.h == 1].copy()
    b["y"], b["date"] = np.log(b.actual) if b.actual.median() > 100 else b.actual, b.origin
    c = [x for x in ("ly_f", "norm", "f_yoy", "ar", "beh", "mix") if x in b]
    out = []
    for t, g in b.groupby("target"):
        g = g.sort_values("origin").reset_index(drop=True)
        E = pd.DataFrame({m: np.abs(g[m] - g.actual) for m in c})
        g["qty12"], g["beh12"] = np.nan, np.nan
        for i in range(len(g)):
            past = (g.known < g.origin[i]) & (g.origin >= g.origin[i] - pd.DateOffset(years=5))
            for name, use in (("qty12", [m for m in c if m in ("norm", "f_yoy", "ar")]), ("beh12", c)):
                e = E.loc[past, use].mean().dropna()
                if past.sum() >= 24 and len(e):
                    w = np.exp(-8 * np.log(e / e.min())) * g.loc[i, e.index].notna()
                    g.loc[i, name] = float((g.loc[i, e.index].fillna(0) * w).sum() / w.sum())
        out.append(g.assign(key=t, actor={"kill": "농가(월 도축)", "imports": "수입업체(돼지 수입)", "onion_imports": "수입업체(양파 수입)", "stock_dom": "유통(국내산 재고)", "stock_imp": "유통(수입 재고)", "belly_dom": "유통(국내 삼겹살 재고)", "belly_imp": "유통(수입 삼겹살 재고)", "use": "소비(겉보기 소비)"}.get(t, t)))
    r = pd.concat(out, ignore_index=True)
    r["last"], r["norm_"], r["y"] = r.f_yoy, r.norm, r.actual
    r[["key", "actor", "date", "h", "goal", "y", "ly", "f_yoy", "norm", "ar", "beh", "mix", "qty12", "beh12"]].to_parquet(OUT / "behav_month.parquet")


def score() -> None:
    rows = []
    for part, simple in (("ship", ["last", "avg", "ly", "norm"]), ("margin", ["last", "ly", "back"]), ("month", ["ly", "f_yoy", "norm", "ar"])):
        d = pd.read_parquet(OUT / f"behav_{part}.parquet")
        if "goal" not in d:
            d["goal"] = (d.date + pd.to_timedelta(d.h // 2 + 1, "D")).dt.strftime("%Y-%m")
        for per, (a, b) in {"dev": ("2016-01", "2021-12"), "head": HEAD}.items():
            for (ac, k, h), g in [*d[d.goal.between(a, b)].groupby(["actor", "key", "h"]), *[((x, "전체", h), g) for (x, h), g in d[d.goal.between(a, b)].groupby(["actor", "h"]) if g.key.nunique() > 1]]:
                g = g.dropna(subset=["y", "qty12", "beh12", *simple])
                if len(g) < 20:
                    continue
                e = {m: ape(g[m], g.y) for m in [*simple, "qty12", "beh12"]}
                if k == "전체":                                                                  # 품목마다 같은 무게
                    e = {m: v / g.groupby("key").key.transform("size").to_numpy() * len(g) / g.key.nunique() for m, v in e.items()}
                me = {m: v.mean() for m, v in e.items()}
                best = min(simple, key=me.get)
                r = {"period": per, "actor": ac, "key": k, "h": h, "n": len(g), "months": g.goal.nunique(), "best_simple": best, "simple": me[best], "qty12": me["qty12"], "beh12": me["beh12"]}
                for nm, x, y in (("vs_simple", "beh12", best), ("price_info", "beh12", "qty12")):
                    lo, hi, p = boot(g.goal, e[x] - e[y])
                    r |= {f"{nm}_pct": (1 - me[x] / me[y]) * 100, f"{nm}_low": -hi / me[y] * 100, f"{nm}_high": -lo / me[y] * 100, f"{nm}_p": p}
                rows.append(r)
    r = pd.DataFrame(rows)
    r["pass15"] = (r.vs_simple_pct >= 15) & (r.vs_simple_low > 0)
    r.to_csv(OUT / "behav12.csv", index=False)
    print(r[(r.period == "head")].round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("ship", "margin", "month", "score"), required=True)
    {"ship": ship, "margin": margin, "month": month, "score": score}[ap.parse_args().part]()
