"""9차 결합: 전문가들의 과거 표본 밖 오차만으로 해마다 가중치를 정한다. 부류 가중치를 먼저 배우고 줄마다 조금씩 옮긴다.

가중치는 0 이상, 합 1. 그해 1월 1일 전에 정답이 나온 예측만 쓴다. 비어 있는 전문가 값은 lgbs 값으로 채운다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

EXPERTS = ["zero", "ma7", "season_half", "season_full", "normal", "last_year", "lgb0", "lgbs", "lgbn", "rid", "krid", "fm_t", "kr_imp_t"]
CORE = ("lgbs", "lgbn", "krid", "rid")  # 시작 가중치가 같은 전문가
FIRST = 2017
CAT_PULL, KEY_PULL = 0.05, 0.6  # 시작값으로 당기는 세기. 줄 쪽이 훨씬 세다
CLIP = 3.0


def solve(E: np.ndarray, w0: np.ndarray, pull: float, rounds: int = 4) -> np.ndarray:
    """min mean|E w| + 당김, w>=0, 합 1. 절댓값 오차는 다시 무게를 준 최소제곱으로 푼다(큰 오차 몇 개에 끌려가지 않게)."""
    n, k = E.shape
    w = w0
    for _ in range(rounds):
        r = np.abs(E @ w)
        v = 1 / np.maximum(r, 0.05)
        H = (E * v[:, None]).T @ E / n
        s = np.trace(H) / k
        # 합 1 제약은 큰 벌점으로
        a = np.linalg.cholesky(H + pull * s * np.eye(k) + 1e4 * s * np.ones((k, k))).T
        b = np.linalg.solve(a.T, pull * s * w0 + 1e4 * s)
        w = nnls(a, b)[0]
        w = w / w.sum()
    return w


def fit_predict(d: pd.DataFrame, experts: list[str] = EXPERTS, name: str = "r9", last: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """d는 한 대상의 줄. (예측을 붙인 표, 해·줄별 가중치)"""
    d = d.reset_index(drop=True).assign(zero=0.0)
    use = [c for c in experts if c in d and d[c].notna().any()]
    P = d[use].to_numpy(dtype=float).copy()
    fill = d.lgbs.to_numpy()
    P = np.where(np.isfinite(P), P, fill[:, None])
    y = d.y.to_numpy()
    year, known = d.date.dt.year.to_numpy(), d.known.to_numpy()
    ok = np.isfinite(y) & np.isfinite(P).all(axis=1)
    out, logs = np.full(len(d), np.nan), []
    w0 = np.array([1.0 if c in CORE else 0.0 for c in use])
    w0 /= w0.sum()
    keys, cats = d.key.to_numpy(), d["cat"].to_numpy()
    for yr in range(FIRST, last + 1):
        past, te = ok & (known < np.datetime64(f"{yr}-01-01")), (year == yr) & np.isfinite(P).all(axis=1)
        if not te.any():
            continue
        scale = pd.Series(np.abs(y[past])).groupby(keys[past]).mean().clip(lower=0.003)
        allm = scale.median()
        for cat in np.unique(cats[te]):
            a = past & (cats == cat)
            wc = w0
            if a.sum() >= 300:
                sc = pd.Series(keys[a]).map(scale).to_numpy()[:, None]
                n_key = pd.Series(keys[a]).map(pd.Series(keys[a]).value_counts()).to_numpy()[:, None]
                E = np.clip((y[a][:, None] - P[a]) / sc, -CLIP * 2, CLIP * 2) / np.sqrt(n_key / n_key.mean())
                wc = solve(E, w0, CAT_PULL)
            for key in np.unique(keys[te & (cats == cat)]):
                b, t = past & (keys == key), te & (keys == key)
                w = wc
                if b.sum() >= 300:
                    s = scale.get(key, allm)
                    w = solve(np.clip((y[b][:, None] - P[b]) / s, -CLIP * 2, CLIP * 2), wc, KEY_PULL)
                out[t] = P[t] @ w
                logs.append({"key": key, "year": yr, **dict(zip(use, w.round(4)))})
    return d.assign(**{name: out}), pd.DataFrame(logs)
