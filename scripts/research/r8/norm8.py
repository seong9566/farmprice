"""8차 덧붙임 1(채점 뒤 추가, 탐색): 줄마다 변동 크기가 달라 전역 모델이 안정적인 품목(깐마늘, 쌀 등)을 망치는 문제를 고친 변형 g8n.

    OMP_NUM_THREADS=4 python scripts/research/r8/norm8.py --out out/r8      # pred8n.parquet

정답(로그 변화)을 그 줄의 최근 1년 같은 기간 변화의 표준편차로 나눠 배우고, 예측에 다시 곱한다. 나머지는 model8과 같다(특징, 해마다 다시 배움).
g8n = 나무 모델과 릿지의 평균. g8w = 줄 × 대상마다 그해 1월 1일 전에 정답이 나온 표본 밖 성적으로 {현재 가격, 계절 절반, 평년, g8, g8n} 가운데 하나를 고른 값(걷는 창 선택).
계획서에 없던 후보이므로 판정에 쓰지 않고 다음 차수의 후보로만 적는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import frame8 as F
import lightgbm as lgb
import model8 as M
import numpy as np
import pandas as pd

SCALE = {"d1": "chg1", "d3": "chg3", "d7": "chg7", "d14": "chg14", "d30": "chg30", "a7": "chg7", "a30": "chg30", "m0": "chg14", "m1": "chg30", "m3": "chg90", "m6": "chg90"}
CHOICES = ("now", "season_half", "normal", "g8", "g8n")


def run_target(f: pd.DataFrame, t: str) -> pd.DataFrame:
    d = M.table(f, t)
    sd = d.groupby("key")[SCALE[t]].transform(lambda s: s.rolling(250, min_periods=60).std())
    d["scale"] = sd.fillna(d.groupby("key")[SCALE[t]].transform(lambda s: s.expanding(20).std())).clip(lower=0.003)
    d["log_scale"] = np.log(d["scale"])
    d["z"] = d.y / d["scale"]
    cols = M.ALL + ["log_scale"]
    lg, rg, year = np.full(len(d), np.nan), np.full(len(d), np.nan), d.date.dt.year.to_numpy()
    for y in M.YEARS:
        tr = (d.known < pd.Timestamp(y, 1, 1)).to_numpy() & d.z.notna().to_numpy()
        te = (year == y) & d["scale"].notna().to_numpy()
        if te.sum() == 0 or tr.sum() < 5000:
            continue
        a, b = d[tr], d[te]
        lg[te] = lgb.LGBMRegressor(objective="l1", **M.LGB).fit(M.design(a, cols), a.z.clip(-8, 8)).predict(M.design(b, cols)) * b["scale"]
        rg[te] = M.RidgeModel().fit(a.assign(y=a.z.clip(-8, 8)), cols).predict(b) * b["scale"]
    return d.assign(lgbm_n=lg, ridge_n=rg, g8n=(lg + rg) / 2)[["key", "date", "target", "lgbm_n", "ridge_n", "g8n"]]


def select(p: pd.DataFrame) -> pd.Series:
    """줄 × 대상 × 해마다, 그해 1월 1일 전에 정답이 공개된 줄의 평균 절대 오차가 가장 작은 후보."""
    out = pd.Series(np.nan, p.index)
    p = p.assign(now=0.0)
    year = p.date.dt.year
    for (key, t), g in p.groupby(["key", "target"]):
        for y in sorted(year[g.index].unique()):
            past = g[(g.known < pd.Timestamp(y, 1, 1)) & g.y.notna() & g.g8n.notna() & g.g8.notna()]
            cur = g.index[year[g.index] == y]
            if len(past) < 100:
                out[cur] = 0.0
                continue
            err = {c: (past[c] - past.y).abs().mean() for c in CHOICES if past[c].notna().mean() > 0.9}
            best = min(err, key=err.get)
            out[cur] = p.loc[cur, best].fillna(0.0)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    f = pd.read_parquet(a.out / "frame8.parquet")
    n = pd.concat([run_target(f, t) for t in F.TARGETS], ignore_index=True)
    p = pd.read_parquet(a.out / "pred8.parquet").merge(n, how="left", on=["key", "date", "target"])
    p["g8w"] = select(p)
    p[["key", "date", "target", "lgbm_n", "ridge_n", "g8n", "g8w"]].to_parquet(a.out / "pred8n.parquet")
    print(len(p), p.g8n.notna().sum())
