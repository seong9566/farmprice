"""장기 시장 기억(H4): 지금과 비슷했던 과거 장면을 찾아 그 뒤에 벌어진 일을 예측에 쓴다.

    python scripts/research/r13/memory13.py --t m1     # r13/memory_m1.parquet (줄마다 예측, 이웃 다섯, 거리)

기억 창고에는 예측 날짜보다 먼저 정답이 공개된(known < d) 장면만 들어 있다. 표준화 상수는 2013년 말까지의 값이다.
한 장면 = (줄, 날짜)의 상태 벡터(값의 수준·흐름·변동·계절·다른 품목의 움직임)와 그 뒤의 움직임 ÷ 그 줄의 평소 크기.
검색 셋: own 같은 줄의 과거만, cat 같은 부류의 모든 줄, dtw 최근 60거래일 모양(평균·폭을 맞춘 뒤 12점으로 줄인 조각 거리)
서로 붙은 날은 같은 사건이므로 같은 줄에서 45일 안의 이웃은 하나만 쓴다.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from common13 import OUT, SIX
from learn13 import T0, scale, table

C = {"chg7": 1.0, "chg30": 1.5, "chg90": 1.0, "vs_ma30": 1.0, "norm_dev": 2.0, "yoy": 1.0, "vol30": 0.7, "sin1": 1.5, "cos1": 1.5, "U": 2.0, "cat_chg30": 0.5, "range90": 0.5}
K = 20


def shape(d: pd.DataFrame) -> np.ndarray:
    """줄마다 최근 60거래일 로그 가격을 12점으로 줄여 평균 0, 폭 1로 맞춘 모양."""
    out = np.full((len(d), 12), np.nan, np.float32)
    for _, g in d.groupby("key"):
        v, pos = g.now.to_numpy(), g.index.to_numpy()
        for i in range(59, len(v)):
            w = v[i - 59:i + 1].reshape(12, 5).mean(1)
            out[pos[i]] = (w - w.mean()) / max(w.std(), 0.01)
    return out


def run(t: str, keys=SIX) -> pd.DataFrame:
    d = table(t)
    s = scale(d)
    a = d[d.date < T0]
    cols = list(C)
    mu, sd = a[cols].mean(), a[cols].std()
    V = (((d[cols] - mu) / sd).clip(-4, 4).fillna(0) * pd.Series(C)).to_numpy(np.float32)
    H = shape(d)
    y = np.clip(d.y.to_numpy() / s, -6, 6)
    kn = d.known.to_numpy()
    ok = np.isfinite(y)
    day = d.date.to_numpy()
    out = []
    for key in keys:
        q = np.flatnonzero((d.key == key).to_numpy() & (d.date >= T0).to_numpy())
        own = np.flatnonzero((d.key == key).to_numpy() & ok)
        cat = np.flatnonzero((d["cat"] == d["cat"][q[0]]).to_numpy() & ok)
        for i in q:
            r = {"key": key, "date": d.date[i], "now": d.now[i], "y": d.y[i], "known": d.known[i], "scale": s[i]}
            for nm, pool, M in (("own", own, V), ("cat", cat, V), ("dtw", cat, H)):
                p = pool[kn[pool] < day[i]]
                if len(p) < 200 or not np.isfinite(M[i]).all():
                    continue
                e = ((M[p] - M[i]) ** 2).sum(1)
                e = np.where(np.isfinite(e), e, np.inf)
                o = np.argpartition(e, min(400, len(e) - 1))[:400]
                o = o[np.argsort(e[o])]
                used, got = {}, []
                for j in o:
                    z = p[j]
                    c = d.key.iat[z] if nm != "own" else key
                    dn = day[z].astype("datetime64[D]").astype(int)
                    if all(abs(dn - u) >= 45 for u in used.get(c, ())):
                        used.setdefault(c, []).append(dn)
                        got.append((z, e[j]))
                    if len(got) == K:
                        break
                z, dist = np.array([g[0] for g in got]), np.sqrt(np.array([g[1] for g in got]))
                w = np.exp(-dist / max(np.median(dist), 1e-6))
                r[nm], r[f"{nm}_sd"], r[f"{nm}_dist"] = float((w * y[z]).sum() / w.sum() * s[i]), float(np.std(y[z]) * s[i]), float(dist[:5].mean())
                if nm != "dtw":
                    r[f"{nm}_near"] = "|".join(f"{d.key.iat[k]}@{pd.Timestamp(day[k]).date()}@{y[k] * s[k]:.3f}" for k in z[:5])
            out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", required=True)
    ap.add_argument("--keys", nargs="*", default=list(SIX))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    r = run(a.t, a.keys)
    r.to_parquet(OUT / f"memory_{a.t}{a.tag}.parquet")
    print(a.t, r.shape)
