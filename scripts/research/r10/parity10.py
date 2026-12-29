"""과거 시험 = 실전인가: 운영 엔진을 지난 날짜로 돌려(그날까지의 자료만, 그해 1월 1일까지 공개된 정답으로 배움) 나온 값이 과거 시험(walk)의 같은 날 값과 같은지 본다.

    python scripts/research/r10/parity10.py --w <작업 폴더> --setup <setup10 폴더> --home <빈 폴더> --year 2026 --days 2026-03-10 2026-07-21    # parity10.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import engine10 as E
import score10 as C

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("w", "setup", "home"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--days", nargs="+", required=True)
    a = ap.parse_args()
    at = lambda d: datetime.fromisoformat(d).replace(hour=9, tzinfo=E.KST)
    e = E.Engine(a.home, at(f"{a.year}-01-01"))
    if e.active() is None:
        e.init(a.setup / "baseline", a.setup / "history")
        print("모델", e.train(threads=4))
    ref = C.load(a.w)
    rows = []
    for day in a.days:
        g = E.Engine(a.home, at(day))
        s, m = g.series()
        f = g.frame(s, m)
        _, models, _ = g.load_models()
        for t, b in models.items():
            q = E.M.table(f, t)
            q = q[q.date == q.groupby("key").date.transform("max")].reset_index(drop=True)
            q = q[(g.today - q.date).dt.days <= E.MAX_GAP].reset_index(drop=True)
            p = b.predict(q)
            q["live"] = p[list(E.M.EXPERTS)].mean(axis=1)
            q["live"] = np.where(p.grp.notna(), (q.live + p.grp) / 2, q.live)
            z = q[["key", "date", "live"]].merge(ref[ref.target == t][["key", "date", "g10"]], on=["key", "date"])
            rows += [{"day": day, "target": t, "key": k, "live": v, "backtest": w, "diff_pct": abs(np.expm1(v - w)) * 100} for k, v, w in zip(z.key, z.live, z.g10)]
    r = pd.DataFrame(rows)
    r.to_csv(a.w / "r10/parity10.csv", index=False)
    print(r.groupby("day").diff_pct.agg(["size", "median", "max", lambda s: (s < 0.01).mean() * 100]).round(5).to_string())
    print(r.sort_values("diff_pct").tail(8).to_string())
