"""상승·보합·하락 확률과 급등락의 시점·폭·지속·복귀.

    python scripts/research/r10/direction10.py --w <작업 폴더>    # head10_direction.csv, head10_direction_cal.csv, head10_spike_life.csv

방향: 80% 구간(bands10, 그때까지의 정답으로만 만든 것)을 정규분포 폭으로 바꿔 '3% 넘게 오름 / 그 사이 / 3% 넘게 내림'의 확률을 낸다(깐마늘처럼 잘 안 움직이는 줄도 같은 3%).
비교 기준: 같은 줄·같은 달의 지난 해들에 있었던 비율(그때까지 공개된 정답만).  점수: 세 확률의 Brier 합.
복귀: 급등락(기준 spike_cut, 사건은 줄마다 30일에 한 번) 뒤 30일 가격. 예측(d30)이 '되돌아온다'고 한 방향이 맞았는지도 본다(서술, 사후).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

BAND, HEAD = np.log(1.03), "2022-01-01"


def climate(d: pd.DataFrame, up: pd.Series, dn: pd.Series) -> pd.DataFrame:
    """줄 × 달의 지난 해 비율. 그해 1월 1일까지 공개된 정답만."""
    out = pd.DataFrame(np.nan, d.index, ["cu", "cd"])
    for y in range(2022, d.date.dt.year.max() + 1):
        a, b = d.known < pd.Timestamp(y, 1, 1), d.date.dt.year == y
        g = pd.DataFrame({"key": d.key[a], "m": d.date[a].dt.month, "cu": up[a].astype(float), "cd": dn[a].astype(float)}).groupby(["key", "m"])[["cu", "cd"]].mean()
        out.loc[b] = g.reindex(pd.MultiIndex.from_arrays([d.key[b], d.date[b].dt.month])).to_numpy()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    w = ap.parse_args().w
    b = pd.read_parquet(w / "r10/bands10.parquet", columns=["key", "date", "known", "y", "p", "lo80", "hi80", "now", "space", "target"])
    main = set(pd.read_csv(w / "r8/spike_cut.csv").key)
    b = b[(b.space == "pool") & b.key.isin(main) & b.target.isin(["D7", "D30", "NM"]) & b.y.notna()].reset_index(drop=True)
    rows, cal = [], []
    for t, d in b.groupby("target"):
        d = d.reset_index(drop=True)
        up, dn = d.y > BAND, d.y < -BAND
        sd, mid = (d.hi80 - d.lo80) / (2 * 1.2816), (d.hi80 + d.lo80) / 2
        pu, pd_ = 1 - norm.cdf((BAND - mid) / sd), norm.cdf((-BAND - mid) / sd)
        c = climate(d, up, dn)
        i = (d.date >= HEAD) & np.isfinite(sd) & c.cu.notna()
        q = pd.DataFrame({"key": d.key, "up": up, "dn": dn, "pu": pu, "pd": pd_, "cu": c.cu, "cd": c.cd})[i]
        brier = lambda a, z, q=q: (q[a] - q.up) ** 2 + (q[z] - q.dn) ** 2 + ((1 - q[a] - q[z]) - (1 - q.up.astype(float) - q.dn)) ** 2
        q["b"], q["bc"] = brier("pu", "pd"), brier("cu", "cd")
        pick = lambda a, z, q=q: np.select([(q[a] > q[z]) & (q[a] > 1 - q[a] - q[z]), q[z] > 1 - q[a] - q[z]], [1, -1], 0)
        real = q.up.astype(int) - q.dn.astype(int)
        q["hit"], q["hitc"] = pick("pu", "pd") == real, pick("cu", "cd") == real
        for key, g in q.groupby("key"):
            rows.append({"target": t, "key": key, "n": len(g), "brier": g.b.mean(), "brier_climate": g.bc.mean(), "skill": 1 - g.b.mean() / g.bc.mean(), "hit_pct": g.hit.mean() * 100, "hit_climate_pct": g.hitc.mean() * 100})
        for side, p in (("up", "pu"), ("dn", "pd")):
            for k, g in q.groupby(pd.cut(q[p], [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1]), observed=True):
                cal.append({"target": t, "side": side, "bin": str(k), "n": len(g), "mean_prob": g[p].mean() * 100, "observed": g[side].mean() * 100})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(w / "r10/head10_direction.csv", index=False)
    pd.DataFrame(cal).round(2).to_csv(w / "r10/head10_direction_cal.csv", index=False)
    print(r.groupby("target")[["brier", "brier_climate", "skill", "hit_pct", "hit_climate_pct"]].median().round(3), r.groupby("target").skill.apply(lambda s: (s > 0).sum()), pd.DataFrame(cal).round(1).to_string())

    s, cut = pd.read_parquet(w / "base/series8.parquet"), pd.read_csv(w / "r8/spike_cut.csv").set_index("key").cut
    fc = b[b.target == "D30"].set_index(["key", "date"]).p
    f7 = b[b.target == "D7"].set_index(["key", "date"]).p
    life = []
    for key, g in s[s.key.isin(main)].groupby("key"):
        x = g.set_index("date").x.sort_index()
        at = lambda d, x=x: x.iloc[i] if (i := x.index.searchsorted(d)) < len(x) and x.index[i] <= d + pd.Timedelta(days=7) else np.nan
        prev = pd.Series([x.iloc[j] if (j := x.index.searchsorted(d - pd.Timedelta(days=7), side="right") - 1) >= 0 and (d - x.index[j]).days <= 14 else np.nan for d in x.index], x.index)
        ch, last = x - prev, {1: pd.Timestamp(0), -1: pd.Timestamp(0)}
        for d in x.index[(ch.abs() > cut[key]) & (x.index >= HEAD) & (x.index <= "2026-10-31")]:
            side = int(np.sign(ch[d]))
            if (d - last[side]).days < 30:
                continue
            last[side] = d
            y30 = at(d + pd.Timedelta(days=30)) - x[d]
            before = f7.get((key, x.index[max(x.index.searchsorted(d - pd.Timedelta(days=7), side="right") - 1, 0)]), np.nan)
            life.append({"key": key, "date": d, "side": "up" if side > 0 else "dn", "size_pct": np.expm1(ch[d]) * 100, "predicted7_pct": np.expm1(before) * 100, "after30_pct": np.expm1(y30) * 100, "predicted30_pct": np.expm1(fc.get((key, d), np.nan)) * 100, "returned": float(side * (y30 + ch[d]) <= np.log(1.05)) if np.isfinite(y30) else np.nan})
    v = pd.DataFrame(life)
    v.round(3).to_csv(w / "r10/head10_spike_life.csv", index=False)
    q = v.dropna(subset=["after30_pct", "predicted30_pct"])
    q = q.assign(same=np.sign(q.after30_pct) == np.sign(q.predicted30_pct), err=((1 + q.predicted30_pct / 100) / (1 + q.after30_pct / 100) - 1).abs() * 100, keep=(1 / (1 + q.after30_pct / 100) - 1).abs() * 100, caught=q.predicted7_pct / q.size_pct)
    print(q.groupby("side")[["size_pct", "predicted7_pct", "after30_pct", "returned", "same", "err", "keep"]].agg("mean").round(2), len(q))
