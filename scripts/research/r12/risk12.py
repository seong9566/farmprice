"""위험 예측(H7): 7·14·30일 뒤 급등·폭락 확률, 큰 예측 실패 확률, 공급 부족·과잉 확률.

    python scripts/research/r12/risk12.py --part fit --h 30 --side up     # r12/risk_30_up.parquet (해마다 1월 1일에 다시 배움)
    python scripts/research/r12/risk12.py --part supply                    # r12/risk_supply.csv
    python scripts/research/r12/risk12.py --part score                     # risk12.csv, risk12_items.csv, risk12_lead.csv, risk12_cal.csv, risk12_factor.csv

사건: 목표일 가격 ÷ 기준일 가격이 품목별 문턱(8차에서 2021년까지의 자료로 정한 spike_cut)을 넘음. 보조: ±20%.
p12  = LightGBM(63개 줄을 함께)과 로지스틱의 평균을, 앞 해들의 표본 밖 확률로 다시 맞춘 값(배우는 해보다 앞의 두 해는 맞추지 않은 값)
p10  = 10차 확률(7·30일만 있음)     base = 배우는 기간의 발생률(품목·계절 무시)     season = 품목×달의 발생률(줄인 추정)
경보: 배우는 줄의 표본 밖 확률에서 정밀도 50%를 지키며 재현율이 가장 큰 문턱
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from common12 import HEAD, HERE, OUT, W, holm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
X = ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "vs_ma90", "vol30", "yoy", "norm_dev", "mid_gap", "spread", "seoul_gap", "heads_week", "heads_month", "sin1", "cos1", "sin2", "cos2", "dow", "to_festival", "from_festival", "cat_chg7", "all_chg7", "cat_chg30", "all_chg30", "still", "range90", "volr", "c_move1", "c_move3", "c_lead", "c_lead7"]
GROUP = {"최근 가격 움직임": ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "vs_ma90", "range90"], "평소 변동성": ["vol30", "volr", "still", "cutz", "cut"], "평년·전년 대비 수준": ["yoy", "norm_dev", "mtd_gap"], "계절·명절": ["sin1", "cos1", "sin2", "cos2", "dow", "to_festival", "from_festival", "U", "ngap"], "다른 품목·도시": ["cat_chg7", "all_chg7", "cat_chg30", "all_chg30", "mid_gap", "spread", "seoul_gap", "c_move1", "c_move3", "c_lead", "c_lead7"], "물량(반입·마릿수)": ["heads_week", "heads_month", "a7", "a30", "ayoy", "gap_ship"], "10차 예측 폭": ["g", "gz", "dis"]}


def table(h: int) -> pd.DataFrame:
    t = f"d{h}"
    f = pd.read_parquet(OUT / "frame10.parquet", columns=["key", "cat", "date", "now", *X, f"y_{t}", f"known_{t}", f"U_{t}", f"N_{t}"])
    f = f[f.date >= "2014-01-01"]
    p = pd.read_parquet(W / "r10/pred10.parquet", columns=["key", "date", "target", "g10", "lgb", "lgbr", "rid", "krid"])
    p = p[p.target == t]
    p["dis"] = p[["lgb", "lgbr", "rid", "krid"]].std(axis=1)
    f = f.merge(p[["key", "date", "g10", "dis"]], on=["key", "date"], how="inner").rename(columns={"g10": "g"})
    cut = pd.read_csv(W / "r10start/baseline/spike_cut.csv").set_index("key").cut
    f["cut"] = f.key.map(cut)
    f = f[f.cut.notna()].copy()
    vol = f.vol30.clip(lower=0.003) * np.sqrt(h)
    f["cutz"], f["gz"], f["U"], f["ngap"] = f.cut / vol, f.g / vol, f[f"U_{t}"], f[f"N_{t}"] - f.now
    b = pd.read_parquet(OUT / "behav_ship.parquet")                                 # 행동 예측: 앞으로의 출하가 지난 30일보다 얼마나 늘거나 줄까(2020년부터 표본 밖)
    b = b[b.h == (7 if h == 7 else 30)][["key", "date", "beh12", "r30"]]
    f = f.merge(b.assign(gap_ship=b.beh12 - b.r30)[["key", "date", "gap_ship"]], on=["key", "date"], how="left")
    v = pd.read_parquet(W / "r9/volume9.parquet", columns=["key", "date", "kg"]).pivot_table(index="date", columns="key", values="kg").sort_index()
    v = v.reindex(pd.date_range(v.index[0], v.index[-1])).fillna(0)
    m7, m30 = v.rolling(7).sum(), v.rolling(30).sum()
    a = pd.concat({"a7": np.log(m7.clip(lower=1) * 30 / 7 / m30.clip(lower=1)), "a30": np.log(m30.clip(lower=1) / m30.shift(30).clip(lower=1)), "ayoy": np.log(m30.clip(lower=1) / m30.shift(364).clip(lower=1))}, axis=1).stack(future_stack=True).reset_index()
    a.columns = ["date", "key", *a.columns[2:]]
    f = f.merge(a, on=["key", "date"], how="left")
    f["y"], f["known"] = f[f"y_{t}"] - f.now, f[f"known_{t}"]
    f["goal"] = (f.date + pd.Timedelta(days=h)).dt.strftime("%Y-%m")
    return f.sort_values(["date", "key"]).reset_index(drop=True)


FEATS = [c for g in GROUP.values() for c in g if c != "mtd_gap"]
PAR = dict(objective="binary", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, reg_lambda=20.0, max_bin=63, verbose=-1, num_threads=1, random_state=12)


def threshold(p: np.ndarray, hit: np.ndarray, need: float = 0.5) -> float:
    o = np.argsort(-p)
    tp = np.cumsum(hit[o])
    prec = tp / np.arange(1, len(o) + 1)
    ok = np.flatnonzero((prec >= need) & (np.arange(1, len(o) + 1) >= 30))
    return float(p[o][ok[-1]]) if len(ok) else np.inf


def fit(h: int, side: str) -> None:
    f = table(h)
    s = 1 if side == "up" else -1
    f["hit"] = np.where(f.y.notna(), (s * f.y > f.cut).astype(float), np.nan)
    f["hit20"] = np.where(f.y.notna(), (np.expm1(f.y) >= 0.2 if s > 0 else np.expm1(f.y) <= -0.2).astype(float), np.nan)
    logit = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    L = ["gz", "cutz", "chg7", "chg30", "vs_ma30", "yoy", "norm_dev", "vol30", "U", "a7", "ayoy", "gap_ship", "cat_chg7"]
    out, fac = [], []
    for y in range(2017, 2027):
        st = pd.Timestamp(y, 1, 1)
        a, z = f[(f.known < st) & f.hit.notna()], f[f.date.dt.year == y]
        if a.hit.sum() < 50 or z.empty:
            continue
        Z = z[["key", "cat", "date", "goal", "now", "y", "cut", "hit", "hit20", "g"]].copy()
        m = lgb.LGBMClassifier(**PAR).fit(a[FEATS], a.hit)
        Z["tree"] = m.predict_proba(z[FEATS])[:, 1]
        mu, sd = a[L].mean(), a[L].std().replace(0, 1)
        q = lambda d: ((d[L] - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
        Q = lambda d: np.column_stack([q(d), q(d)[:, :1] ** 2, q(d)[:, 0] * q(d)[:, 1]])
        Z["logi"] = LogisticRegression(alpha=0.001, max_iter=300).fit(Q(a), a.hit).predict_proba(Q(z))[:, 1]
        Z["raw"], Z["base"] = (Z.tree + Z.logi) / 2, a.hit.mean()
        g = a.assign(mo=a.date.dt.month).groupby(["key", "mo"]).hit.agg(["sum", "size"])
        k = a.groupby("key").hit.mean()
        sea = (g["sum"] + 60 * k.reindex(g.index.get_level_values(0)).to_numpy()) / (g["size"] + 60)
        Z["season"] = [sea.get((i, d.month), k.get(i, a.hit.mean())) for i, d in zip(z.key, z.date)]
        past = pd.concat(out) if out else None
        Z["p12"], Z["alarm"] = Z.raw, 0
        if past is not None:
            c = past[(past.date + pd.Timedelta(days=h + 5) < st) & past.hit.notna()]
            if c.hit.sum() >= 50 and c.date.dt.year.nunique() >= 2:
                cal = LogisticRegression(alpha=1e-4).fit(np.column_stack([logit(c.raw)]), c.hit)
                Z["p12"] = cal.predict_proba(np.column_stack([logit(Z.raw)]))[:, 1]
                Z["alarm"] = (Z.raw >= threshold(c.raw.to_numpy(), c.hit.to_numpy())).astype(int)
        w = m.predict_proba(z[FEATS], pred_contrib=True)
        w = np.abs(w[:, : len(FEATS)]).mean(axis=0)
        fac.append(pd.Series(w, FEATS).rename(y))
        out.append(Z)
    r = pd.concat(out, ignore_index=True)
    if h in (7, 30):
        e = pd.read_parquet(W / f"r10/risk/d{h}.parquet", columns=["key", "date", "p_up" if s > 0 else "p_dn"])
        r = r.merge(e.rename(columns={"p_up": "p10", "p_dn": "p10"}), on=["key", "date"], how="left")
    r.assign(h=h, side=side).to_parquet(OUT / f"risk_{h}_{side}.parquet")
    pd.DataFrame(fac).T.reset_index(names="feat").assign(h=h, side=side).to_csv(OUT / f"risk_{h}_{side}_fac.csv", index=False)
    print(h, side, r.shape, r.hit.mean())


def supply() -> None:
    """공급 부족·과잉: 앞으로 30일의 하루 물량이 평년(앞선 세 해 같은 때) 대비 20% 넘게 적거나 많을 확률. 행동 모델의 예측을 로지스틱으로 확률로 바꾼다."""
    b = pd.read_parquet(OUT / "behav_ship.parquet")
    b = b[b.norm.notna() & b.y.notna()].copy()
    rows = []
    for (ac, h), g in b.groupby(["actor", "h"]):
        g = g.assign(goal=(g.date + pd.to_timedelta(h // 2 + 1, "D")).dt.strftime("%Y-%m"), d=g.y - g.norm, x=g.beh12 - g.norm, x0=g.avg - g.norm)
        for name, s in (("부족(-20%)", -1), ("과잉(+20%)", 1)):
            g["hit"] = (s * g.d > np.log(1.2)).astype(int)
            out = []
            for y in range(2022, 2027):
                a, z = g[g.date + pd.Timedelta(days=h + 2) < pd.Timestamp(y, 1, 1)], g[g.date.dt.year == y]
                if a.hit.sum() < 30 or z.empty:
                    continue
                m = LogisticRegression(alpha=1e-4).fit(a[["x"]], a.hit)
                m0 = LogisticRegression(alpha=1e-4).fit(a[["x0"]], a.hit)
                out.append(z.assign(p=m.predict_proba(z[["x"]])[:, 1], p0=m0.predict_proba(z[["x0"]])[:, 1], b=a.hit.mean()))
            if out:
                z = pd.concat(out)
                rows.append({"actor": ac, "h": h, "event": name, "n": len(z), "rate": z.hit.mean(), "auc": roc_auc_score(z.hit, z.p), "auc_simple": roc_auc_score(z.hit, z.p0), "pr_auc": average_precision_score(z.hit, z.p), "brier": brier_score_loss(z.hit, z.p), "brier_base": brier_score_loss(z.hit, z.b)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "risk_supply.csv", index=False)
    print(r.round(3).to_string())


def stats(g: pd.DataFrame, col: str, hit: str = "hit") -> dict:
    z = g.dropna(subset=[col, hit])
    if z[hit].nunique() < 2:
        return {}
    return {"auc": roc_auc_score(z[hit], z[col]), "pr_auc": average_precision_score(z[hit], z[col]), "brier": brier_score_loss(z[hit], z[col].clip(0, 1))}


def auc_boot(z: pd.DataFrame, a: str, b: str, n: int = 300) -> tuple[float, float, float]:
    """달 블록 부트스트랩으로 본 AUC 차이."""
    from scipy.stats import rankdata

    def auc(p, h, w):                                                               # 무게를 준 AUC
        o = np.argsort(p, kind="stable")
        p, h, w = p[o], h[o], w[o]
        neg = np.cumsum(w * (1 - h))
        i = np.searchsorted(p, p, side="left")
        j = np.searchsorted(p, p, side="right")
        c = np.r_[0, neg]
        return ((c[i] + c[j]) / 2 * w * h).sum() / ((w * h).sum() * neg[-1])

    z = z.dropna(subset=[a, b, "hit"])
    blk, code = np.unique(z.goal, return_inverse=True)
    rng, d = np.random.default_rng(12), []
    pa, pb, h = rankdata(z[a]), rankdata(z[b]), z.hit.to_numpy()
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(blk), len(blk)), minlength=len(blk))[code].astype(float)
        d.append(auc(pa, h, w) - auc(pb, h, w))
    d = np.array(d)
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95)), float(min(1, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / n)))


def lead(d: pd.DataFrame, side: str) -> pd.DataFrame:
    """처음 문턱을 넘은 날(30일 전 값 대비, 앞 60일 동안 사건이 없었음)과 그 앞 45일 안의 첫 경보."""
    s = 1 if side == "up" else -1
    rows = []
    for k, g in d.groupby("key"):
        p = g.set_index("date").now.sort_index()
        back = p.reindex(p.index.union(p.index - pd.Timedelta(days=30))).ffill(limit=5).reindex(p.index - pd.Timedelta(days=30)).to_numpy()
        on = pd.Series(s * (p.to_numpy() - back) > g.cut.iloc[0], p.index)
        al, last = g[g.alarm == 1].date.sort_values(), pd.Timestamp("2000-01-01")
        for t in on[on].index:
            if (t - last).days > 60:
                w = al[(al < t) & (al >= t - pd.Timedelta(days=45))]
                rows.append({"key": k, "side": side, "event": t, "lead": (t - w.iloc[0]).days if len(w) else np.nan})
            last = t
    return pd.DataFrame(rows)


def score() -> None:
    rows, items, leads, cal, big = [], [], [], [], []
    old = ["onion", "clove", "apple", "pear", "beef", "pork"]
    for h in (7, 14, 30):
        for side in ("up", "dn"):
            d = pd.read_parquet(OUT / f"risk_{h}_{side}.parquet")
            v = d[d.goal.between(*HEAD) & d.hit.notna()]
            for grp, g in {"63개 줄": v, "기존 6개": v[v.key.isin(old)]}.items():
                r = {"h": h, "side": side, "group": grp, "n": len(g), "events": int(g.hit.sum()), "rate": g.hit.mean(), "event_months": g[g.hit == 1].goal.nunique()}
                for c in ("p12", "tree", "logi", "p10", "season", "base"):
                    if c in g:
                        r |= {f"{c}_{k}": x for k, x in stats(g, c).items()}
                r["p12_auc20"] = stats(g.assign(**{"hit": g.hit20}), "p12").get("auc")
                a = g[g.alarm == 1]
                r |= {"alarms": len(a), "precision": a.hit.mean() if len(a) else np.nan, "recall": a.hit.sum() / max(1, g.hit.sum()), "false_alarm_rate": (1 - a.hit).sum() / max(1, (g.hit == 0).sum())}
                ref = "p10" if "p10" in g else "season"
                r["ref"] = ref
                r["d_low"], r["d_high"], r["p"] = auc_boot(g, "p12", ref)
                rows.append(r)
            for k, g in v.groupby("key"):
                a = g[g.alarm == 1]
                items.append({"h": h, "side": side, "key": k, "n": len(g), "events": int(g.hit.sum()), "event_months": g[g.hit == 1].goal.nunique(), "rate": g.hit.mean(), **{f"p12_{a_}": x for a_, x in stats(g, "p12").items()}, **({f"p10_{a_}": x for a_, x in stats(g, "p10").items()} if "p10" in g else {}), "brier_base": float(((g.hit - g.season) ** 2).mean()), "alarms": len(a), "precision": a.hit.mean() if len(a) else np.nan, "recall": a.hit.sum() / g.hit.sum() if g.hit.sum() else np.nan})
            b = pd.cut(v.p12, [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1], include_lowest=True)
            cal.append(v.groupby(b, observed=True).agg(p=("p12", "mean"), hit=("hit", "mean"), n=("hit", "size")).reset_index(names="bin").assign(h=h, side=side))
            if h == 30:
                leads.append(lead(d[(d.date >= "2022-01-01")], side))
        # 큰 예측 실패: 예측 폭과 변동성으로 '10차 오차가 품목 평소의 2.5배를 넘을' 확률. 앞 해들로만 배운다
        u, dn = (pd.read_parquet(OUT / f"risk_{h}_{s}.parquet") for s in ("up", "dn"))
        e = u[["key", "date", "goal", "y", "g", "p12"]].merge(dn[["key", "date", "p12"]], on=["key", "date"], suffixes=("_u", "_d")).dropna(subset=["y"])
        e["err"] = np.abs(np.expm1(e.g - e.y))
        out = []
        for y in range(2020, 2027):
            st = pd.Timestamp(y, 1, 1)
            a, z = e[e.date + pd.Timedelta(days=h + 5) < st], e[e.date.dt.year == y].copy()
            m = a.groupby("key").err.median()
            ah, z["hit"] = (a.err > 2.5 * a.key.map(m)).astype(int), (z.err > 2.5 * z.key.map(m)).astype(int)
            q = lambda t: np.column_stack([np.log(t.p12_u.clip(0.002)), np.log(t.p12_d.clip(0.002)), t.g.abs()])
            z["p"], z["b"] = LogisticRegression(alpha=1e-4, max_iter=300).fit(q(a), ah).predict_proba(q(z))[:, 1], ah.mean()
            out.append(z)
        z = pd.concat(out)
        z = z[z.goal.between(*HEAD)]
        big.append({"h": h, "n": len(z), "rate": z.hit.mean(), "auc": roc_auc_score(z.hit, z.p), "brier": brier_score_loss(z.hit, z.p), "brier_base": brier_score_loss(z.hit, z.b)})
    R = pd.DataFrame(rows)
    i = (R.group == "63개 줄") & (R.ref == "p10")
    R.loc[i, "p_holm"] = holm(R.p[i])
    R.to_csv(OUT / "risk12.csv", index=False)
    I = pd.DataFrame(items)
    I["recommend"] = (I.p12_auc >= 0.75) & (I.p12_brier < I.brier_base) & (I.precision >= 0.5) & (I.event_months >= 10) & (I.alarms >= 10)
    I.to_csv(OUT / "risk12_items.csv", index=False)
    Lx = pd.concat(leads)
    Lx.to_csv(OUT / "risk12_lead.csv", index=False)
    pd.concat(cal).to_csv(OUT / "risk12_cal.csv", index=False)
    pd.DataFrame(big).to_csv(OUT / "risk12_big_error.csv", index=False)
    fc = pd.concat([pd.read_csv(x) for x in OUT.glob("risk_*_fac.csv")])
    yr = [c for c in fc if str(c).isdigit()]
    fc["w"], back = fc[yr].mean(axis=1), {c: g for g, v in GROUP.items() for c in v}
    fc["group"] = fc.feat.map(back)
    s = fc.groupby(["h", "side", "group"]).w.sum()
    (s / s.groupby(level=[0, 1]).transform("sum") * 100).rename("share_pct").reset_index().to_csv(OUT / "risk12_factor.csv", index=False)
    print(R.round(3).T.to_string())
    print(pd.DataFrame(big).round(3))
    print("추천 조건을 모두 채운 칸:", I[I.recommend][["h", "side", "key", "p12_auc", "precision", "recall", "event_months"]].round(2).to_string())
    print(Lx.groupby("side").lead.agg(["size", "count", "median"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("fit", "supply", "score"), required=True)
    ap.add_argument("--h", type=int, default=30)
    ap.add_argument("--side", default="up")
    a = ap.parse_args()
    fit(a.h, a.side) if a.part == "fit" else {"supply": supply, "score": score}[a.part]()
