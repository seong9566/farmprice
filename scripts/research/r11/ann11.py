"""연간 고정 예측: 11월 말에 이듬해 열두 달을 한 번에. 7차부터 쓴 줄(ann7)에서 운영 예측과 가상 시장을 견준다.

    python scripts/research/r11/ann11.py --until 2021 --out ann_dev
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import onionfc11 as F
import pork11 as P

COLS = ["oper", "last", "normal", "last_year", "sim", "half", "anchor"]


def table(until: int) -> pd.DataFrame:
    a = pd.read_parquet(D.W / "r11/ann7.parquet")
    a["year"] = a.month.str[:4].astype(int)
    a = a[a.year <= until]
    o = [pd.Period(c, "M").end_time.normalize() for c in sorted(a.cut.unique())]
    s = pd.concat([F.run(o, 13, paths=300, firms=20, rho=0.8, kappa=0.3).assign(item="onion"), P.run(o, 13, 300).assign(item="pork")])
    s["cut"], s["h"] = s.origin.dt.to_period("M").astype(str), s.k
    a = a.merge(s[["item", "cut", "h", "sim"]], on=["item", "cut", "h"], how="left")
    a["half"] = (a.oper + a.sim) / 2
    a["anchor"] = a.oper + 0.3 * (a.sim - a.oper)
    return a


def score(a: pd.DataFrame, by=("item",)) -> pd.DataFrame:
    e = pd.DataFrame({c: np.abs(np.expm1(a[c] - a.actual)) * 100 for c in COLS})
    return e.groupby([a[b] for b in by]).mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", type=int, default=2021)
    ap.add_argument("--first", type=int, default=2017)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = table(a.until)
    t.to_parquet(D.W / f"r11/{a.out}_pred.parquet")
    t = t[t.year >= a.first]
    score(t).to_csv(D.W / f"r11/{a.out}.csv")
    print(score(t).round(2)); print(score(t[t["item"].isin(["onion", "pork"])], ("item", "year")).round(1))
