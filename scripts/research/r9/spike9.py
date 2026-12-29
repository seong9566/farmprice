"""9차 급등락: 기준일에 내는 급등·급락 확률과, 확률이 높을 때만 점 예측을 옮긴 r9s.

    python scripts/research/r9/spike9.py --work out/r9 --r8 out/r8 --period dev|head    # spike9.parquet, <기간>_spike_prob.csv, <기간>_spike_error.csv, <기간>_spike_cal.csv

확률 모델은 LightGBM 분류(8차 특징 + 9차 새 자료). 문턱은 8차와 같다(spike_cut). 해마다 1월 1일에 다시 배운다.
r9s: 급등 확률이 급락 확률보다 크고 그 줄의 지난 표본 밖 확률의 90번째 백분위수를 넘는 날에만, 과거 같은 상황에서 r9가 남긴 오차의 중앙값을 더한다(급락도 같음). 나머지 날은 r9 그대로.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import model9 as N
import score8 as S8
from score7 import block_ci
from score9 import MEAN, NAME, PERIOD, SPAN, ape

TARGETS = ("d7", "d30", "m1")
FIRST, FIX_FROM = 2015, 2017


def probs(f: pd.DataFrame, t: str, cut: pd.Series, last: int) -> pd.DataFrame:
    d = N.table(f, t)
    cols = [*N.M.ALL, *N.NEWCOLS]
    c = d.key.map(cut)
    d["up"], d["dn"] = np.where(d.y.notna(), d.y > np.log1p(c), np.nan), np.where(d.y.notna(), d.y < np.log1p(-c.clip(upper=0.9)), np.nan)
    par = {**N.M.LGB, "n_estimators": 200, "max_bin": 63, "num_threads": 4}
    year = d.date.dt.year.to_numpy()
    d["p_up"], d["p_dn"] = np.nan, np.nan
    for y in range(FIRST, last + 1):
        tr, te = d.y.notna() & (d.known < pd.Timestamp(y, 1, 1)), year == y
        if te.any() and tr.sum() > 5000:
            for s in ("up", "dn"):
                m = lgb.LGBMClassifier(**par).fit(N.M.design(d[tr], cols), d.loc[tr, s].astype(int))
                d.loc[te, f"p_{s}"] = m.predict_proba(N.M.design(d[te], cols))[:, 1]
    return d[["key", "cat", "kind", "date", "target", "y", "known", "up", "dn", "p_up", "p_dn"]]


def shift(d: pd.DataFrame) -> np.ndarray:
    """확률이 아주 높은 날에만 r9를 옮긴다. 옮기는 폭은 그해 전에 정답이 나온 날들에서만 구한다."""
    out = d.r9.to_numpy().copy()
    year = d.date.dt.year.to_numpy()
    err = (d.y - d.r9).to_numpy()
    for (key,), g in d.groupby(["key"]):
        pos = d.index.get_indexer(g.index)
        for y in np.unique(year[pos]):
            if y < FIX_FROM:
                continue
            past = pos[(d.known.to_numpy()[pos] < np.datetime64(f"{y}-01-01")) & np.isfinite(err[pos]) & np.isfinite(d.p_up.to_numpy()[pos])]
            cur = pos[year[pos] == y]
            if len(past) < 250:
                continue
            for s, o in (("p_up", "p_dn"), ("p_dn", "p_up")):
                p, q = d[s].to_numpy(), d[o].to_numpy()
                cut = np.quantile(p[past], 0.9)
                hot = past[(p[past] >= cut) & (p[past] > q[past])]
                if len(hot) >= 20:
                    now = cur[(p[cur] >= cut) & (p[cur] > q[cur])]
                    out[now] += np.median(err[hot]) * len(hot) / (len(hot) + 40)
    return out


def score(d: pd.DataFrame, period: str) -> dict[str, pd.DataFrame]:
    lo, hi = PERIOD[period]
    prob, err, cal = [], [], []
    d = d[d.y.notna() & d.r9.notna() & d.p_up.notna()].copy()
    day = d.target.map(SPAN)
    d["block"] = np.where(day.notna(), (d.date + pd.to_timedelta(day.fillna(0), unit="D")).dt.to_period("M").astype(str), (d.date.dt.to_period("M") + 1).astype(str))
    d = d[(d.block >= lo) & (d.block <= hi)]
    for (key, t), g in d.groupby(["key", "target"], sort=False):
        if len(g) < 100 or g.block.nunique() < 8:
            continue
        for s in ("up", "dn"):
            y, p, old = g[s].to_numpy(float), g[f"p_{s}"].to_numpy(), g[f"o_{s}"].to_numpy(float)
            base = y.mean()
            row = {"key": key, "target": NAME[t], "side": s, "n": len(g), "rate": base * 100, "auc": S8.auc(y, p), "auc_r8": S8.auc(y, old) if np.isfinite(old).all() else np.nan, "brier": ((p - y) ** 2).mean(),
                   "brier_base": base * (1 - base), "event_blocks": g.block[y == 1].nunique()}
            row["skill"] = 1 - row["brier"] / row["brier_base"] if row["brier_base"] else np.nan
            prob.append(row)
            seg = g[y == 1]
            if seg.block.nunique() >= 6:
                a, b = ape(seg.r9, seg.y), ape(seg.r9s, seg.y)
                l, h = block_ci(seg.block.to_numpy(), b - a)
                err.append({"key": key, "target": NAME[t], "seg": s, "n": len(seg), "r9": a.mean(), "r9s": b.mean(), "gain_pct": (1 - b.mean() / a.mean()) * 100, "ci_low": l, "ci_high": h})
        calm = g[(g.up == 0) & (g.dn == 0)]
        for name, seg in (("평상시", calm), ("전체", g)):
            a, b = ape(seg.r9, seg.y), ape(seg.r9s, seg.y)
            top = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()
            l, h = block_ci(seg.block.to_numpy(), b - a)
            err.append({"key": key, "target": NAME[t], "seg": name, "n": len(seg), "r9": a.mean(), "r9s": b.mean(), "gain_pct": (1 - b.mean() / a.mean()) * 100, "ci_low": l, "ci_high": h, "top10_r9": top(a), "top10_r9s": top(b)})
    for t, g in d.groupby("target"):
        for s in ("up", "dn"):
            for name, q in g.groupby(pd.cut(g[f"p_{s}"], [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True), observed=True):
                cal.append({"target": NAME[t], "side": s, "bin": str(name), "n": len(q), "mean_prob": q[f"p_{s}"].mean() * 100, "observed": q[s].mean() * 100})
    return {"spike_prob": pd.DataFrame(prob), "spike_error": pd.DataFrame(err), "spike_cal": pd.DataFrame(cal)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    a = ap.parse_args()
    cut = pd.read_csv(a.r8 / "spike_cut.csv", index_col=0).cut
    path = a.work / "spike9.parquet"
    if path.exists():
        d = pd.read_parquet(path)
    else:
        f = pd.read_parquet(a.work / "frame9.parquet")
        d = pd.concat([probs(f, t, cut, 2026) for t in TARGETS], ignore_index=True)
        d.to_parquet(path)
    e = pd.read_parquet(a.work / "experts9.parquet", columns=["key", "date", "target", *MEAN])
    e["r9"] = e[MEAN].mean(axis=1).where(e.lgbs.notna())
    d = d.merge(e[["key", "date", "target", "r9"]], on=["key", "date", "target"], how="left")
    o = pd.read_parquet(a.r8 / "pred8.parquet", columns=["key", "date", "target", "p_up", "p_dn"]).rename(columns={"p_up": "o_up", "p_dn": "o_dn"})
    d = d.merge(o, on=["key", "date", "target"], how="left")
    if a.period == "dev":
        d = d[d.date < "2022-01-01"].reset_index(drop=True)
    parts = [g.assign(r9s=shift(g.reset_index(drop=True))) for _, g in d.groupby("target", sort=False)]
    d = pd.concat(parts, ignore_index=True)
    if a.period == "head":
        d.to_parquet(a.work / "spike9_pred.parquet")
    for name, t in score(d, a.period).items():
        t.round(4).to_csv(a.work / f"{a.period}_{name}.csv", index=False)
        print(name, len(t))
