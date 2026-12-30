"""실전 기록에 나란히 적을 1~9차 모델의 값. 이 값들은 매일 다시 만들 수 없는 재료(경매·월보·시계열 AI 등)를 쓰므로 한 번만 만든다.

    python scripts/research/r10/tracks10.py --w <작업 폴더> --issued 2026-12-29 --to <home>/history/tracks.csv

r9: 9차 주 후보(관측 2026-12-24).  best19: 1~7차 최고로 뽑힌 모델(관측 2026-12-22, 기존 여섯 품목만).  r9b: 둘의 평균.
관측일이 10차(12-28)보다 오래되므로 같은 출발선이 아니다. 관측일을 함께 적는다. 목표일은 발행일 기준으로 맞추고 사이 거리는 이어서 구한다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
SPAN, NAME = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30}, {"NM": "m1", "M3": "m3", "M6": "m6"}


def spans(v: dict[int, float], gap: int) -> dict[str, float]:
    xs = np.array([0, *sorted(v)], float)
    ys = np.array([0.0, *[v[k] for k in sorted(v)]])
    f = lambda h: float(np.interp(h, xs, ys))
    out = {t: f(h + gap) for t, h in SPAN.items()}
    return out | {t: float(np.log(np.mean([np.exp(f(j + gap)) for j in range(1, n + 1)]))) for t, n in (("a7", 7), ("a30", 30))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--issued", required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    day, rows = pd.Timestamp(a.issued), []
    e = pd.read_parquet(a.w / "r9/pred9.parquet", columns=["key", "date", "target", "now", "r9"])
    e = e[e.date == e.groupby("key").date.transform("max")]
    for key, g in e.groupby("key"):
        gap = (day - g.date.iat[0]).days
        if gap > 10:
            continue
        v = dict(zip(g.target, g.r9))
        got = spans({SPAN[t]: v[t] for t in SPAN if t in v}, gap) | {t: v[t] for t in ("m0", "m1", "m2", "m3", "m6", "m12") if t in v}
        rows += [{"series": key, "target_name": t, "model": "r9", "price": float(np.exp(g.now.iat[0] + y)), "observed_at": str(g.date.iat[0].date())} for t, y in got.items() if np.isfinite(y)]
    t = pd.read_csv(a.w / "r8/old_table.csv")
    t = t[t["view"] == "all"].set_index(["item", "target"]).prior_method
    d, m = pd.read_parquet(a.w / "r7/day7_pred.parquet"), pd.read_parquet(a.w / "r7/mon7_pred.parquet")
    d, m = d[d.date == d.groupby("item").date.transform("max")], m[m.date.notna()]
    m = m[m.origin == m.groupby("item").origin.transform("max")]
    for item in d["item"].unique():
        g = d[d["item"] == item]
        v = {}
        for name, h in (("D7", 7), ("D30", 30)):
            q = g[g.target == name.lower()]
            col = t.get((item, name))
            if len(q) and col in q and np.isfinite(q[col].iat[0]):
                v[h] = float(q[col].iat[0] - q.now.iat[0])
        gap, now, obs = (day - g.date.iat[0]).days, g.now.iat[0], str(g.date.iat[0].date())
        if len(v) == 2:
            rows += [{"series": item, "target_name": k, "model": "best19", "price": float(np.exp(now + y)), "observed_at": obs} for k, y in spans(v, gap).items()]
        for name, k in NAME.items():
            q = m[(m["item"] == item) & (m.k == int(k[1:])) & (m.goal == str(day.to_period("M") + int(k[1:])))]
            col = t.get((item, name))
            if len(q):
                p = q[col].iat[0] if col in q and np.isfinite(q[col].iat[0]) else q.r7_served.iat[0]
                rows.append({"series": item, "target_name": k, "model": "best19", "price": float(np.exp(p)), "observed_at": obs})
    r = pd.DataFrame(rows)
    w = r.pivot(index=["series", "target_name"], columns="model", values="price").dropna()
    r = pd.concat([r, pd.DataFrame({"series": w.index.get_level_values(0), "target_name": w.index.get_level_values(1), "model": "r9b", "price": np.sqrt(w.r9 * w.best19).to_numpy(), "observed_at": "2026-12-22"})])
    r.assign(issued=a.issued, price=r.price.round(1)).to_csv(a.to, index=False)
    print(r.groupby("model").size())
