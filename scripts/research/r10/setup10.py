"""engine10 init에 줄 두 폴더를 만든다: 과거 원자료(baseline)와 과거 표본 밖 예측(history).

    python scripts/research/r10/setup10.py --w <작업 폴더> --to <폴더>    # <폴더>/baseline, <폴더>/history
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import cut10 as K
from score10 import load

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
    t = pd.read_csv(a.w / "r10/serve_mape.csv").rename(columns={"key": "series", "serve_mape": "mape"})[["series", "target_name", "mape"]]
    c = pd.read_parquet(a.w / "r10/cut10_2026-11.parquet")
    c = c[(c.goal >= "2022-01") & c.actual.notna()]
    e = (np.exp(c.c10 - c.actual) - 1).abs() * 100
    cut = [pd.DataFrame({"target_name": c.target, "series": "pork_cut:" + c.part + f"|{name}", "mape": e})[i].groupby(["series", "target_name"]).mape.mean().reset_index()
           for name, i in (("23일 기준", c.index.isin(K.view(c, 23).index)), ("말일 기준", c.index.isin(K.view(c, 31).index)), ("발행일 기준", c.index >= 0))]
    pd.concat([t, *cut])[["series", "target_name", "mape"]].round(3).to_csv(h / "backtest_mape.csv", index=False)
    b10 = pd.read_parquet(a.w / "r10/bands10.parquet")
    b10 = b10[(b10.space == "old") & b10.lo80.notna()].sort_values("date").drop_duplicates(["key", "target"], keep="last")
    cols = [f"{x}{v}" for v in ("50", "80", "90") for x in ("lo", "hi")]
    b10[cols] = b10[cols].sub(b10.p, axis=0)
    b10[["key", "target", "date", *cols]].round(5).to_csv(h / "old_band.csv", index=False)
    print(sorted(str(x.relative_to(a.to)) for x in a.to.rglob("*") if x.is_file())[-8:])
