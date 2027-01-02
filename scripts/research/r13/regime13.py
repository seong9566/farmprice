"""시장 상태 인식(H5): 날마다, 그날까지의 값만으로 상태를 정한다. 나중에 전체를 보고 정한 상태(사후)와 견준다.

    python scripts/research/r13/regime13.py fit --item onion     # r13/regime_<품목>.parquet
    python scripts/research/r13/regime13.py score                # regime13.parquet, regime13_break.csv, regime13_score.csv

상태: 은닉 마르코프(세 상태). 재료는 주간 수익률의 절댓값, 4주 방향, 평년 대비 수준, 최근 변동성. 상태 번호는 변동성 순서(0 차분, 1 보통, 2 거침).
  실시간 = 앞으로만 계산한 여과 확률, 해마다 1월 1일에 그때까지 자료로 다시 맞춤       사후 = 전체 기간에 맞춘 평활 확률
구조 변화: 사후 = ruptures(PELT)로 로그 가격(계절 뺀)의 수준 변화, 실시간 = CUSUM과 페이지-힝클리 경보
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from common13 import OUT, SIX

warnings.filterwarnings("ignore")
F = ["absr", "trend", "level", "vol"]


def feats(item: str) -> pd.DataFrame:
    f = pd.read_parquet(OUT / "frame13.parquet", columns=["key", "date", "now", "ma7", "chg7", "chg30", "vol30", "norm_dev"])
    f = f[f.key == item].sort_values("date").set_index("date")
    g = pd.DataFrame({"absr": np.log(f.chg7.abs() + 0.003), "trend": f.chg30, "level": f.norm_dev.fillna(0), "vol": np.log(f.vol30 + 0.002)})
    g["now"], g["nd"] = f.now, f.norm_dev
    return g.dropna(subset=F)


def forward(m, X: np.ndarray, start=None) -> np.ndarray:
    """여과 확률: 앞의 값만 쓴다."""
    ll = m._compute_log_likelihood(X)
    a = np.empty_like(ll)
    p = m.startprob_ if start is None else start
    for i in range(len(X)):
        q = np.log((p if i == 0 else a[i - 1] @ m.transmat_) + 1e-300) + ll[i]
        q -= q.max()
        a[i] = np.exp(q) / np.exp(q).sum()
    return a


def hmm(X: np.ndarray):
    from hmmlearn.hmm import GaussianHMM

    best = None
    for s in range(3):
        m = GaussianHMM(3, "diag", n_iter=60, random_state=s, min_covar=0.02)
        m.fit(X)
        v = m.score(X)
        if best is None or v > best[0]:
            best = (v, m)
    m = best[1]
    o = np.argsort(m.means_[:, 3] + m.means_[:, 0])
    return m, o


def fit(item: str) -> None:
    g = feats(item)
    X = g[F].to_numpy()
    mu, sd = X.mean(0), X.std(0)
    m, o = hmm((X - mu) / sd)                                              # 사후: 전체를 보고
    g["post"] = np.argsort(o)[m.predict_proba((X - mu) / sd).argmax(1)]
    g["state"], g["p2"] = np.nan, np.nan
    for y in range(2013, g.index.max().year + 1):
        i = g.index < pd.Timestamp(y, 1, 1)
        z = g.index.year == y
        if i.sum() < 300 or not z.any():
            continue
        a, b = X[i].mean(0), X[i].std(0)
        m, o = hmm((X[i] - a) / b)
        r = forward(m, (X[i | z] - a) / b)[i.sum():]
        g.loc[z, "state"], g.loc[z, "p2"] = np.argsort(o)[r.argmax(1)], r[:, o[2]]
    g.assign(item=item).reset_index().to_parquet(OUT / f"regime_{item}.parquet")


def cusum(x: pd.Series, k: float, h: float, warm: int = 120) -> list[pd.Timestamp]:
    """실시간 구조 변화 경보. 기준(평균·폭)은 마지막 경보 뒤의 값으로만 만들고, 경보 뒤 다시 배운다."""
    out, v, t = [], x.to_numpy(), x.index
    s = 0
    up = dn = 0.0
    for i in range(len(v)):
        if i - s < warm:
            up = dn = 0.0
            continue
        a = v[s:i - 5]
        z = (v[i] - a.mean()) / max(a.std(), 0.03)
        up, dn = max(0.0, up + z - k), max(0.0, dn - z - k)
        if up > h or dn > h:
            out.append(t[i])
            s = i
            up = dn = 0.0
    return out


def score() -> None:
    import ruptures as rpt
    from sklearn.metrics import cohen_kappa_score

    al = pd.concat([pd.read_parquet(OUT / f"regime_{i}.parquet") for i in SIX])
    al.dropna(subset=["state"])[["item", "date", "state", "p2", "post"]].to_parquet(OUT / "regime13.parquet")
    rows, brk = [], []
    for i, g in al.groupby("item"):
        v = g.dropna(subset=["state"])
        for per, (a, b) in {"A": ("2016", "2021"), "B": ("2022", "2026")}.items():
            q = v[(v.date >= a) & (v.date < str(int(b) + 1))]
            ch = q.post.ne(q.post.shift()).cumsum()
            lag = []
            for _, r in q.groupby(ch):                                     # 사후 상태가 바뀐 뒤 실시간이 따라잡은 날수(10거래일 넘게 이어진 상태만)
                if len(r) >= 10:
                    hit = np.flatnonzero(r.state.to_numpy() == r.post.to_numpy())
                    lag.append((r.date.iloc[hit[0]] - r.date.iloc[0]).days if len(hit) else np.nan)
            t2 = q.post == 2
            rows.append({"item": i, "period": per, "n": len(q), "agree_pct": (q.state == q.post).mean() * 100, "kappa": cohen_kappa_score(q.state.astype(int), q.post.astype(int)), "rough_recall": ((q.state == 2) & t2).sum() / max(1, t2.sum()), "rough_precision": ((q.state == 2) & t2).sum() / max(1, (q.state == 2).sum()), "episodes": len(lag), "caught_pct": np.isfinite(lag).mean() * 100, "median_lag_days": np.nanmedian(lag), "mean_lag_days": np.nanmean(lag)})
        x = g.set_index("date").nd.dropna()
        w = x.resample("W").mean().dropna()
        pts = rpt.Pelt("l2", min_size=13, jump=1).fit(w.to_numpy()[:, None]).predict(pen=3 * np.log(len(w)) * w.diff().var() * 8)
        post = [w.index[p] for p in pts[:-1]]
        live = cusum(x[x.index >= "2012"], 0.5, 12.0)
        for p in post:
            a = [t for t in live if pd.Timedelta(days=-14) <= t - p <= pd.Timedelta(days=120)]
            brk.append({"item": i, "break": p.date(), "alarm": a[0].date() if a else None, "lag_days": (a[0] - p).days if a else np.nan})
        for t in live:
            if not any(pd.Timedelta(days=-14) <= t - p <= pd.Timedelta(days=120) for p in post):
                brk.append({"item": i, "break": None, "alarm": t.date(), "lag_days": np.nan})
    r, k = pd.DataFrame(rows), pd.DataFrame(brk)
    r.to_csv(OUT / "regime13_score.csv", index=False)
    k.to_csv(OUT / "regime13_break.csv", index=False)
    print(r.round(2).to_string())
    e = k[k["break"].notna()]
    print("구조 변화", len(e), "잡음", int(e.alarm.notna().sum()), "중앙 늦음", e.lag_days.median(), "헛경보", int(k["break"].isna().sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "score"))
    ap.add_argument("--item")
    a = ap.parse_args()
    fit(a.item) if a.cmd == "fit" else score()
