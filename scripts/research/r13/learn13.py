"""자율 학습 실험실: 같은 자료·같은 식에서 '언제, 얼마나 자주, 무엇을 가지고 다시 배우나'만 바꾼다(H1~H3).

    python scripts/research/r13/learn13.py ridge --t m1     # r13/learn_ridge_m1.parquet
    python scripts/research/r13/learn13.py tree  --t m1     # r13/learn_tree_m1.parquet

릿지는 하루마다 그날 정답이 공개된 줄의 곱셈 합(G, g)을 쌓아 두므로, 어떤 배우는 방식이든 근사 없이 정확히 같은 해를 구한다.
표준화 상수와 줄마다의 크기는 2013년 말까지 공개된 자료로 한 번만 정한다(늦게 시작한 줄은 처음 60개 정답). 뒤로는 바꾸지 않는다.
날짜 τ의 예측에는 known < τ 인 줄만 들어간다.
"""

from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from common13 import OUT

X = ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "vs_ma90", "vol30", "yoy", "norm_dev", "mid_gap", "spread", "seoul_gap", "sin1", "cos1", "sin2", "cos2", "to_festival", "from_festival", "cat_chg7", "all_chg7", "cat_chg30", "all_chg30", "still", "range90", "volr", "c_move1", "c_move3", "c_lead", "c_lead7", "heads_week", "heads_month"]
INTER = ["U", "vs_ma30", "chg7", "norm_dev"]
MISS = ["U", "yoy", "norm_dev", "chg30", "mid_gap"]
T0 = pd.Timestamp("2014-01-01")
D0 = pd.Timestamp("2010-01-01")
POL = {                                                  # 이름: (다시 배우는 때, 기억 방식, 값)
    "해마다": ("Y", "all", 0), "분기마다": ("Q", "all", 0), "달마다": ("M", "all", 0), "주마다": ("W", "all", 0), "날마다": ("D", "all", 0),
    "최근 2년": ("M", "win", 2), "최근 3년": ("M", "win", 3), "최근 5년": ("M", "win", 5),
    "반감기 1년": ("M", "half", 1), "반감기 2년": ("M", "half", 2), "반감기 4년": ("M", "half", 4), "반감기 2년, 날마다": ("D", "half", 2),
    **{f"{y}년 말에 멈춤": ("F", "all", y) for y in (2013, 2015, 2017, 2019, 2021)},
}


def table(t: str) -> pd.DataFrame:
    f = pd.read_parquet(OUT / "frame13.parquet", columns=["key", "cat", "kind", "date", "now", "ma7", *X, f"y_{t}", f"known_{t}", f"U_{t}", f"N_{t}", f"L_{t}"])
    f = f.rename(columns={f"U_{t}": "U"})
    f["N_gap"], f["L_gap"] = f[f"N_{t}"] - f.now, f[f"L_{t}"] - f.now
    f["y"], f["known"] = f[f"y_{t}"] - f.now, pd.to_datetime(f[f"known_{t}"])
    f["base"] = f.ma7 - f.now
    return f[f.date >= "2011-01-01"].drop(columns=[f"y_{t}", f"known_{t}", f"N_{t}", f"L_{t}"]).sort_values(["date", "key"]).reset_index(drop=True)


def scale(d: pd.DataFrame) -> np.ndarray:
    """줄마다 평소 움직임의 크기. 2013년 말까지 공개된 정답, 모자라면 처음 60개. 60개가 차기 전의 줄은 부류 평균."""
    k = d[d.y.notna()].sort_values("known")
    early = k[k.known < T0].groupby("key").y.agg(lambda v: v.abs().mean())
    n = k[k.known < T0].groupby("key").size()
    allm = float(k[k.known < T0].y.abs().mean())
    s = {}
    late = {}
    for key, g in k.groupby("key"):
        if n.get(key, 0) >= 60:
            s[key] = early[key]
        else:
            h = g.head(60)
            s[key], late[key] = h.y.abs().mean(), h.known.max()
    out = d.key.map(s).fillna(allm).to_numpy(float).copy()
    for key, when in late.items():                       # 60개가 공개되기 전에는 전체 평균을 쓴다
        i = ((d.key == key) & (d.date <= when)).to_numpy()
        out[i] = allm
    return np.clip(out, 0.005, None)


def design(d: pd.DataFrame) -> np.ndarray:
    cols = [*X, "U", "N_gap", "L_gap"]
    a = d[d.date < T0]
    mu, sd = a[cols].mean(), a[cols].std().replace(0, 1).fillna(1)
    z = ((d[cols] - mu.fillna(0)) / sd).clip(-5, 5)
    miss = d[MISS].isna().to_numpy(float)
    z = z.fillna(0)
    dum = pd.get_dummies(d["cat"]).to_numpy(float)
    return np.column_stack([np.ones(len(d)), z.to_numpy(), miss, dum, *[z[c].to_numpy()[:, None] * dum for c in INTER]])


def stats(Z: np.ndarray, y: np.ndarray, known: pd.Series, nday: int) -> tuple[np.ndarray, np.ndarray]:
    """known 날짜별 Z'Z, Z'y (하루치)."""
    p = Z.shape[1]
    G, g = np.zeros((nday, p, p), np.float32), np.zeros((nday, p))
    k = (known - D0).dt.days.to_numpy()
    for i in np.unique(k):
        m = k == i
        G[i], g[i] = Z[m].T @ Z[m], Z[m].T @ y[m]
    return G, g


def solve(G, g, lam: float) -> np.ndarray:
    P = np.eye(len(g)) * lam
    P[0, 0] = 1e-6
    return np.linalg.solve(G + P, g)


def refresh_days(kind: str, val: int, first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    if kind == "F":
        return pd.DatetimeIndex([pd.Timestamp(val + 1, 1, 1)])
    r = pd.date_range(first, last, freq={"Y": "YS", "Q": "QS", "M": "MS", "W": "W-MON", "D": "D"}[kind])
    return r.insert(0, first) if len(r) == 0 or r[0] != first else r


def ridge(t: str, lam: float = 100.0) -> pd.DataFrame:
    d = table(t)
    s, Z = scale(d), design(d)
    ok = d.y.notna().to_numpy()
    nday = int((d.date.max() - D0).days) + 2
    seen = ok & ((d.known - D0).dt.days < nday).to_numpy()
    y = np.clip(d.y.to_numpy() / s, -4, 4)
    G, g = stats(Z[seen], y[seen], d.known[seen], nday)
    CG, Cg = np.cumsum(G.astype(float), axis=0), np.cumsum(g, axis=0)
    out = d.loc[d.date >= T0, ["key", "cat", "kind", "date", "now", "y", "known", "base"]].reset_index(drop=True)
    i0 = int((d.date < T0).sum())
    Z1, s1, day = Z[i0:], s[i0:], (d.date[i0:] - D0).dt.days.to_numpy()
    out["scale"] = s1
    for name, (when, mem, v) in POL.items():
        pred = np.full(len(out), np.nan)
        days = refresh_days(when, v, T0, d.date.max())
        nums = ((days - D0).days).to_numpy()
        if mem == "half":
            q = 0.5 ** (1 / (365.25 * v))
            H, h, at = np.zeros_like(CG[0]), np.zeros_like(Cg[0]), 0
        for j, n in enumerate(nums):                      # n일에 쓰는 모델은 known <= n-1
            if mem == "half":
                while at < n:
                    H, h = H * q + G[at], h * q + g[at]
                    at += 1
                w = solve(H, h, lam)
            else:
                A, b = CG[n - 1], Cg[n - 1]
                if mem == "win":
                    lo = n - 1 - int(365.25 * v)
                    if lo >= 0:
                        A, b = A - CG[lo], b - Cg[lo]
                w = solve(A, b, lam)
            hi = nums[j + 1] if j + 1 < len(nums) else 10**9
            m = (day >= n) & (day < hi)
            pred[m] = Z1[m] @ w * s1[m]
        out[name] = pred
    return out


LG = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, colsample_bytree=0.6, subsample=0.7, subsample_freq=1, reg_lambda=10.0, max_bin=63, verbose=-1, num_threads=1, random_state=13)
TP = {"해마다": ("Y", "all", 0), "분기마다": ("Q", "all", 0), "최근 3년": ("Y", "win", 3), "최근 5년": ("Y", "win", 5), "반감기 2년": ("Y", "half", 2), "반감기 4년": ("Y", "half", 4), **{f"{y}년 말에 멈춤": ("F", "all", y) for y in (2013, 2015, 2017, 2019, 2021)}}


def tree(t: str, only: list[str] | None = None) -> pd.DataFrame:
    d = table(t)
    s = scale(d)
    cols = [*X, "U", "N_gap", "L_gap"]
    x = d[cols].astype("float32")
    x["key"], x["cat"] = pd.Categorical(d.key), pd.Categorical(d["cat"])
    y = d.y.to_numpy() / s
    i0 = (d.date >= T0).to_numpy()
    out = d.loc[i0, ["key", "cat", "kind", "date", "now", "y", "known", "base"]].copy()
    memo = {}
    for name in only or TP:
        when, mem, v = TP[name]
        pred = pd.Series(np.nan, out.index)
        days = refresh_days(when, v, T0, d.date.max())
        for j, n in enumerate(days):
            a = (d.y.notna() & (d.known < n)).to_numpy(copy=True)
            w = None
            if mem == "win":
                a &= (d.known >= n - pd.Timedelta(days=int(365.25 * v))).to_numpy()
            if mem == "half":
                w = 0.5 ** ((n - d.known[a]).dt.days.to_numpy() / (365.25 * v))
            hi = days[j + 1] if j + 1 < len(days) else pd.Timestamp("2100-01-01")
            z = ((d.date >= n) & (d.date < hi)).to_numpy()
            k = (n, mem, v if mem != "all" else 0)
            if k not in memo:
                memo[k] = lgb.LGBMRegressor(**LG).fit(x[a], np.clip(y[a], -6, 6), sample_weight=w)
            pred[d.index[z]] = memo[k].predict(x[z]) * s[z]
        out[name] = pred
    return out.reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ridge", "tree"))
    ap.add_argument("--t", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    r = ridge(a.t) if a.cmd == "ridge" else tree(a.t, a.only)
    r.assign(target=a.t).to_parquet(OUT / f"learn_{a.cmd}_{a.t}{a.tag}.parquet")
    print(a.cmd, a.t, r.shape)
