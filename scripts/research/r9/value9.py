"""9차: 앞으로의 실제 가락 물량을 안다고 쳤을 때 r9의 오차가 얼마나 더 줄어드는지 잰다(직선 하나로 고치는 단순한 방법).

    python scripts/research/r9/value9.py --work out/r9    # supply_value.csv

**정답 기간의 실제 물량을 쓰므로 예측이 아니다.** 이론적 상한도 아니다(더 나은 방법이면 더 줄 수 있음). 값이 싸서 물량이 줄거나 비싸서 몰리는 반대 방향의 영향도 섞여 있다.
걷는 창: 그해 1월 1일 전에 정답이 나온 줄로 줄마다 기울기를 배운다(r9가 남긴 오차 = a + b × 물량이 예측을 벗어난 정도). 작은 표본은 부류 기울기 쪽으로 당긴다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from frame9 import VOL
from score7 import block_ci
from score9 import NAME, ape

PULL = 200


def slopes(a: pd.DataFrame, x: str) -> tuple[pd.Series, float]:
    g = a.assign(xy=a[x] * a.e, xx=a[x] ** 2)
    cat = g.groupby("cat")[["xy", "xx"]].sum()
    cat = cat.xy / cat.xx
    k = g.groupby(["key", "cat"])[["xy", "xx"]].sum().reset_index("cat")
    n = g.groupby("key").size()
    return (k.xy / k.xx * n + k["cat"].map(cat) * PULL) / (n + PULL), float((g.xy.sum()) / g.xx.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    p = pd.read_parquet(a.work / "pred9.parquet", columns=["key", "cat", "kind", "date", "target", "y", "known", "r9"])
    v = pd.read_parquet(a.work / "arrive9.parquet", columns=["key", "date", "target", "y", "model"]).dropna().rename(columns={"key": "vkey", "y": "vy", "target": "vt"})
    rows, det = [], []
    for t, vt in (("d7", "w"), ("m1", "m1")):
        q = p[(p.target == t) & p.y.notna() & p.r9.notna()].copy()
        q["vkey"] = q.key.map(VOL)
        q = q.merge(v[v.vt == vt].drop(columns="vt"), on=["vkey", "date"])
        q["e"], q["s"] = q.y - q.r9, (q.vy - q.model).clip(-1, 1)
        q["r9o"] = np.nan
        for y in range(2022, 2027):
            tr, te = q[q.known < pd.Timestamp(y, 1, 1)], q.date.dt.year == y
            b, _ = slopes(tr, "s")
            q.loc[te, "r9o"] = q.r9 + q.key.map(b) * q.s
        q["block"] = (q.date + pd.Timedelta(days=7)).dt.to_period("M").astype(str) if t == "d7" else (q.date.dt.to_period("M") + 1).astype(str)
        q = q[q.r9o.notna() & (q.block <= "2026-11")]
        b, _ = slopes(q, "s")
        for key, g in q.groupby("key"):
            if len(g) < 60 or g.block.nunique() < 8:
                continue
            e0, e1 = ape(g.r9, g.y), ape(g.r9o, g.y)
            lo, hi = block_ci(g.block.to_numpy(), e1 - e0)
            rows.append({"key": key, "cat": g["cat"].iat[0], "target": NAME[t], "n": len(g), "volume_miss_pct": np.expm1(g.s.abs()).mean() * 100, "price_per_10pct_more_volume": b.get(key, np.nan) * 10, "corr": g.e.corr(g.s, method="spearman"),
                         "r9": e0.mean(), "r9_if_volume_known": e1.mean(), "gain_pct": (1 - e1.mean() / e0.mean()) * 100, "ci_low": lo, "ci_high": hi})
    r = pd.DataFrame(rows)
    r.round(3).to_csv(a.work / "supply_value.csv", index=False)
    print(r.sort_values(["target", "gain_pct"], ascending=[True, False]).round(2).to_string())
    print(r.groupby("target")[["r9", "r9_if_volume_known", "gain_pct"]].mean().round(2))
