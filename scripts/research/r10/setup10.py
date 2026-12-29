"""engine10 init에 줄 두 폴더를 만든다: 과거 원자료(baseline)와 과거 표본 밖 예측(history).

    python scripts/research/r10/setup10.py --w <작업 폴더> --to <폴더>    # <폴더>/baseline, <폴더>/history
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cut10 as K
import numpy as np
import pandas as pd
from model10 import EXPERTS
from score10 import load
from stale10 import DAYS, after, path


def stale_ratio(w: Path) -> pd.DataFrame:
    """발행일이 관측일보다 g일 뒤일 때, 같은 이름의 예측(발행일에서 h일 뒤)이 묵지 않은 때보다 몇 배 틀렸나. 줄마다 구해 가운데 값."""
    frames = []
    for t in DAYS:
        d = pd.read_parquet(w / f"r10/walk/{t}.parquet", columns=["key", "date", "now", *EXPERTS])
        frames.append(d.assign(target=t, p=d[list(EXPERTS)].mean(axis=1).where(d.lgb.notna())))
    p = pd.concat(frames).pivot(index=["key", "date"], columns="target", values="p")[list(DAYS)].dropna()
    now = frames[0].set_index(["key", "date"]).now.reindex(p.index).to_numpy()
    s = pd.read_parquet(w / "base/series8.parquet", columns=["key", "date", "x"])
    key, date, v = p.index.get_level_values(0).to_numpy(), pd.DatetimeIndex(p.index.get_level_values(1)), p.to_numpy()
    use = date >= "2022-01-01"
    key, date, v, now = key[use], date[use], v[use], now[use]
    x = {k: g.set_index("date").x.sort_index() for k, g in s.groupby("key")}
    err = {}
    for t, n in (("d1", 1), ("d3", 3), ("d7", 7), ("d14", 14), ("d30", 30), ("a7", 7), ("a30", 30)):
        for g in range(16):
            y = np.full(len(v), np.nan)
            for k in np.unique(key):
                i = np.where(key == k)[0]
                if t[0] == "d":
                    y[i] = after(x[k], date[i] + pd.Timedelta(days=n + g))
                else:
                    q = x[k]
                    cum = np.r_[0, np.exp(q).cumsum()]
                    a, b = (q.index.searchsorted(date[i] + pd.Timedelta(days=z), side="right") for z in (g, g + n))
                    ok = (b - a >= (3 if n == 7 else 15)) & (date[i] + pd.Timedelta(days=g + n) <= q.index[-1])
                    y[i] = np.where(ok, np.log((cum[b] - cum[a]) / np.maximum(b - a, 1)), np.nan)
            f = path(v, n + g) if t[0] == "d" else np.log(np.mean([np.exp(path(v, j + g)) for j in range(1, n + 1)], axis=0))
            err[t, g] = pd.Series(np.abs(np.exp(now + f - y) - 1)).groupby(key).mean()
    return pd.DataFrame([{"target_name": t, "gap_days": g, "ratio": float((e / err[t, 0]).median())} for (t, g), e in err.items()])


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
    r = stale_ratio(a.w)
    r.round(4).to_csv(h / "stale_ratio.csv", index=False)
    print(r.pivot(index="gap_days", columns="target_name", values="ratio").round(2).loc[[0, 1, 3, 5, 10]].to_string())
    print(sorted(str(x.relative_to(a.to)) for x in a.to.rglob("*") if x.is_file())[-8:])
