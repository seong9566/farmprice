"""시험과 실전이 같은 값을 내는가(지시문 16.2). 10차의 302/2,550건 차이의 원인을 재현하고, 11차 규칙으로 고친 뒤 다시 잰다.

    python scripts/research/r11/parity11.py --part full     # 시험: 전체 자료로 표를 만들고 2026-01-01까지의 정답으로 배움
    python scripts/research/r11/parity11.py --part live     # 실전: 2026-01-01 아침에 있던 자료(2025-12-30 관측까지)로 표를 만들고 배움
    python scripts/research/r11/parity11.py --part fit      # 두 표에서 각각 배워 네 날짜를 예측
    python scripts/research/r11/parity11.py --part compare  # parity11.csv

원인 둘(모두 어떤 정답으로 배웠나의 차이이고, 같은 줄의 특징과 정답 값은 서로 같다)
  1 월평균의 known이 그달 말일이라, 시험은 1월 1일 학습에 12월 평균을 넣는다. 실전 아침에는 12월 31일 값이 없어 못 넣는다.
  2 철이 끝나 조사가 멈춘 품목은 그 뒤 조사가 다시 나와야 '그달 평균이 다 찼다'는 것을 안다. 시험은 이듬해 자료까지 보고 넣는다.
11차 규칙(ready): 목표 기간이 끝난 뒤 그 품목의 새 조사가 나온 날 + 공개까지 이틀 <= 학습일. 시험과 실전이 이 함수와 frame 함수를 함께 쓴다.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r10")]
import data11 as D
import frame10 as F
import model10 as M

ASOF = pd.Timestamp("2026-01-01")
SEEN = 2  # 관측일의 값을 받는 데 걸리는 날수(그날 값은 이튿날 오전에 올라온다)
DAYS = ["2026-02-10", "2026-05-19", "2026-08-25", "2026-11-17"]
TARGETS = ("d7", "a30", "m0", "m1", "m3", "m12")


def frame(s: pd.DataFrame, upto: pd.Timestamp) -> pd.DataFrame:
    """그날 아침까지 받은 자료만으로 특징 표를 만든다. 시험도 실전도 이 함수를 쓴다."""
    s = s[s.date <= upto - pd.Timedelta(days=SEEN)]
    m = pd.read_csv(D.W / "r10start/baseline/series_meta.csv")
    F.F.weather = lambda _: pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    f = F.F9.year_ahead(F.F.build(s, m, None).reset_index(drop=True), s)
    own = [F.own_features(g.set_index("date").x).assign(key=k).rename_axis("date").reset_index() for k, g in s.groupby("key", sort=False)]
    return f.merge(pd.concat(own), on=["key", "date"], how="left")


def ready(q: pd.DataFrame, asof: pd.Timestamp, rule: str) -> pd.Series:
    if rule == "r10":
        return q.y.notna() & (q.known < asof)
    out = pd.Series(False, q.index)
    for k, g in q.groupby("key"):
        obs = np.sort(g.date.unique())
        i = np.searchsorted(obs, g.known.to_numpy(), side="left" if q.target.iat[0][0] == "d" else "right")
        nxt = np.where(i < len(obs), obs[np.minimum(i, len(obs) - 1)], np.datetime64("2262-01-01"))
        out[g.index] = np.maximum(nxt, g.known.to_numpy()) + np.timedelta64(SEEN, "D") <= np.datetime64(asof)
    return q.y.notna() & out


def job(a):
    part, t = a
    f = pd.read_parquet(D.W / f"r11/parity_{part}.parquet")
    q = M.table(f, t)
    days = pd.read_parquet(D.W / "r11/parity_days.parquet")
    b = M.table(days, t)
    out = b[["key", "date"]].assign(target=t)
    for rule in ("r10", "r11"):
        a_ = q[ready(q, ASOF, rule)]
        m = M.Bundle(t, threads=1, experts=("lgb", "rid", "krid")).fit(a_)
        out[rule], out[f"rows_{rule}"] = m.predict(b)[["lgb", "rid", "krid"]].mean(axis=1).to_numpy(), len(a_)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("full", "live", "fit", "compare"), required=True)
    a = ap.parse_args()
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    if a.part == "compare":
        x, y = (pd.read_parquet(D.W / f"r11/parity_pred_{p}.parquet") for p in ("full", "live"))
        z = x.merge(y, on=["key", "date", "target"], suffixes=("_시험", "_실전"))
        rows = []
        for r in ("r10", "r11"):
            d = np.abs(np.expm1(z[f"{r}_시험"] - z[f"{r}_실전"])) * 100
            for t, g in [("전체", d), *d.groupby(z.target)]:
                rows.append({"rule": r, "target": t, "n": len(g), "median_pct": g.median(), "max_pct": g.max(), "over_1pct": int((g > 1).sum()), "over_0.01pct": int((g > 0.01).sum())})
        t = pd.DataFrame(rows)
        t.to_csv(D.W / "r11/parity11.csv", index=False)
        print(t.round(5).to_string())
    elif a.part == "fit":
        with ProcessPoolExecutor(4) as ex:
            got = list(ex.map(job, [(p, t) for t in TARGETS for p in ("full", "live")]))
        for i, p in enumerate(("full", "live")):
            pd.concat(got[i::2]).to_parquet(D.W / f"r11/parity_pred_{p}.parquet")
    else:
        if a.part == "full":
            f = frame(s, s.date.max() + pd.Timedelta(days=SEEN))
            f.to_parquet(D.W / "r11/parity_full.parquet")
        else:
            frame(s, ASOF).to_parquet(D.W / "r11/parity_live.parquet")
            f = pd.concat([(lambda g, d=d: g[g.date == g.groupby("key").date.transform("max")].assign(date=pd.Timestamp(d)))(frame(s, pd.Timestamp(d))) for d in DAYS])
            f.to_parquet(D.W / "r11/parity_days.parquet")
