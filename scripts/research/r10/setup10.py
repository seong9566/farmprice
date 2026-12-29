"""engine10 init에 줄 두 폴더를 만든다: 과거 원자료(baseline)와 과거 표본 밖 예측(history).

    python scripts/research/r10/setup10.py --w <작업 폴더> --to <폴더>    # <폴더>/baseline, <폴더>/history
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from score10 import NAME, load

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    b, h = a.to / "baseline", a.to / "history"
    (b / "raw").mkdir(parents=True)
    h.mkdir()
    shutil.copytree(a.w / "data/raw/kamis_wholesale_all", b / "raw/kamis_wholesale_all")
    for src, name in (("base/series8.parquet", "series8.parquet"), ("base/series_meta.csv", "series_meta.csv"), ("r8/spike_cut.csv", "spike_cut.csv"), ("r10/parts.csv", "parts.csv")):
        shutil.copy(a.w / src, b / name)
    e = load(a.w)
    e[e.date >= "2020-06-01"][["key", "cat", "date", "target", "lgb", "lgbr", "rid", "krid", "grp"]].astype({c: "float32" for c in ("lgb", "lgbr", "rid", "krid", "grp")}).to_parquet(h / "oos.parquet")
    p = pd.read_csv(a.w / "r10/head10_pool.csv")
    back = {v: k for k, v in NAME.items()}
    t = p[p["view"] == "all"].assign(series=lambda q: q.key, target_name=lambda q: q.target.map(back), mape=lambda q: q.final_mape)[["series", "target_name", "mape"]]
    o = pd.read_csv(a.w / "r10/head10_old.csv")
    o = o[(o["view"] == "all") & o.target.isin(["NM", "M3", "M6"])].assign(series=lambda q: q["item"], target_name=lambda q: q.target.map(back), mape=lambda q: q.final_mape)[["series", "target_name", "mape"]]
    pd.concat([t, o]).drop_duplicates(["series", "target_name"], keep="last").round(3).to_csv(h / "backtest_mape.csv", index=False)
    b10 = pd.read_parquet(a.w / "r10/bands10.parquet")
    b10 = b10[(b10.space == "old") & b10.lo80.notna()].sort_values("date").drop_duplicates(["key", "target"], keep="last")
    cols = [f"{x}{v}" for v in ("50", "80", "90") for x in ("lo", "hi")]
    b10[cols] = b10[cols].sub(b10.p, axis=0)
    b10[["key", "target", "date", *cols]].round(5).to_csv(h / "old_band.csv", index=False)
    print(sorted(str(x.relative_to(a.to)) for x in a.to.rglob("*") if x.is_file())[-8:])
