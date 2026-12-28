"""8차 전역 모델: 모든 줄을 한 모델로 묶어 배우고, 해마다 1월 1일에 그때까지 정답이 공개된 줄만으로 다시 배운다.

    OMP_NUM_THREADS=4 python scripts/research/r8/model8.py --out out/r8      # pred8.parquet (약 20분)

대상마다 로그 변화(정답 − now)를 맞힌다. g8 = LightGBM(L1)과 릿지의 단순 평균.
함께 만드는 것: 단순 기준, 특징 묶음을 뺀 LightGBM(H4), 급등·급락·방향 확률(H3), 급등락을 반영한 g8s, 걷는 창 오차 분위수 범위.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import frame8 as F
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE = ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "vs_ma90", "vol30", "nobs60", "gap", "in_season", "yoy", "norm_dev",
        "dom", "mtd_gap", "sin1", "cos1", "sin2", "cos2", "dow", "U", "N_gap", "L_gap"]
GROUPS = {
    "cross": ["cat_chg7", "cat_chg30", "all_chg7", "all_chg30"],
    "weather": ["w_ta14", "w_ta30", "w_rain14", "w_rain30", "w_hot14", "w_cold14", "w_wet7"],
    "grade": ["mid_gap", "mid_gap_chg7", "spread", "seoul_gap"],
    "festival": ["to_festival", "from_festival"],
    "heads": ["heads_week", "heads_month"],
}
ALL = BASE + [c for g in GROUPS.values() for c in g]
ABLATE = ("d7", "d30", "m1")  # 특징 묶음의 기여와 확률은 이 대상에서만 잰다
YEARS = range(2017, 2028)
START = "2011-01-01"
OLD_SPIKE = {"beef": 0.05, "pork": 0.05, "onion": 0.10, "apple": 0.10, "pear": 0.10, "apple_rep": 0.10, "pear_rep": 0.10}
FLAT = 0.02
QS = (0.05, 0.10, 0.25, 0.75, 0.90, 0.95)
LGB = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=8)


def table(f: pd.DataFrame, t: str) -> pd.DataFrame:
    d = f[["key", "cat", "kind", "date", "now", "ma7", "ma30", *[c for c in ALL if c in f]]].copy()
    d["U"], d["N_gap"], d["L_gap"] = f[f"U_{t}"], f[f"N_{t}"] - f.now, f[f"L_{t}"] - f.now
    d["y"], d["known"], d["target"] = f[f"y_{t}"] - f.now, f[f"known_{t}"], t
    d["normal"], d["last_year"] = d.N_gap, d.L_gap
    d["season_half"], d["season_full"] = d.ma7 - d.now + 0.5 * d.U.fillna(0), d.ma7 - d.now + d.U.fillna(0)
    return d[d.date >= START].reset_index(drop=True)


def spike_cut(f: pd.DataFrame) -> pd.Series:
    """급등락 문턱(로그가 아닌 비율). 기존 품목은 7차 값, 나머지는 2017~2021년 30일 변화율 절댓값의 80번째 백분위수."""
    c = f[(f.date >= "2017-01-01") & (f.date < "2022-01-01")].assign(a=lambda q: np.expm1(q.y_d30 - q.now).abs()).groupby("key").a.quantile(0.8)
    c = c.reindex(f.key.unique()).fillna(c.median())
    for k in ("clove", "bulb_daeseo", "bulb_nanji", "bulb_hanji"):
        c[k] = 0.05
    for k, v in OLD_SPIKE.items():
        c[k] = v
    return c


def design(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = d[cols].copy()
    x["key"] = d.key.astype("category")
    x["cat"] = d["cat"].astype("category")
    return x


class RidgeModel:
    """표준화하고 빈 값은 0(평균)으로 둔 릿지. 부류 가변수와 빈 값 표시를 넣는다. 정답은 1~99 백분위수로 자른다."""

    def fit(self, d: pd.DataFrame, cols: list[str]):
        self.cols, x = cols, d[cols]
        self.mu, self.sd = x.mean(), x.std().replace(0, 1)
        self.cats = sorted(d["cat"].unique())
        lo, hi = d.y.quantile([0.01, 0.99])
        self.m = Ridge(alpha=10.0).fit(self.x(d), d.y.clip(lo, hi))
        return self

    def x(self, d: pd.DataFrame) -> np.ndarray:
        z = ((d[self.cols] - self.mu) / self.sd).clip(-5, 5)
        miss = z[["U", "yoy", "norm_dev", "chg30", "mid_gap"]].isna().to_numpy().astype(float)
        dum = np.column_stack([(d["cat"] == c).to_numpy().astype(float) for c in self.cats])
        u = z.U.fillna(0).to_numpy()[:, None] * dum  # 계절 움직임의 반영 정도는 부류마다 다르게
        return np.column_stack([z.fillna(0).to_numpy(), miss, dum, u])

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return self.m.predict(self.x(d))


def run_target(f: pd.DataFrame, t: str, cut: pd.Series) -> pd.DataFrame:
    d = table(f, t)
    thr = np.log1p(d.key.map(cut)).to_numpy()
    flat = np.where(d.key.isin(["clove"]), 0.01, FLAT)
    up, dn = (d.y > thr).astype(float), (d.y < np.log1p(-d.key.map(cut).clip(upper=0.9)).to_numpy()).astype(float)
    d["spike_up"], d["spike_dn"] = np.where(d.y.notna(), up, np.nan), np.where(d.y.notna(), dn, np.nan)
    d["dir_up"], d["dir_dn"] = np.where(d.y.notna(), d.y > np.log1p(flat), np.nan), np.where(d.y.notna(), d.y < np.log1p(-flat), np.nan)
    out = {c: np.full(len(d), np.nan) for c in ("lgbm", "ridge", "p_up", "p_dn", "pd_up", "pd_dn", "m_up", "m_dn", *[f"lgbm_no_{g}" for g in GROUPS])}
    year = d.date.dt.year.to_numpy()
    for y in YEARS:
        tr = (d.known < pd.Timestamp(y, 1, 1)).to_numpy() & d.y.notna().to_numpy()
        te = year == y
        if te.sum() == 0 or tr.sum() < 5000:
            continue
        a, b = d[tr], d[te]
        out["lgbm"][te] = lgb.LGBMRegressor(objective="l1", **LGB).fit(design(a, ALL), a.y).predict(design(b, ALL))
        out["ridge"][te] = RidgeModel().fit(a, ALL).predict(b)
        if t in ABLATE:
            for g, cols in GROUPS.items():
                keep = [c for c in ALL if c not in cols]
                out[f"lgbm_no_{g}"][te] = lgb.LGBMRegressor(objective="l1", **LGB).fit(design(a, keep), a.y).predict(design(b, keep))
            for name, lab in (("p_up", "spike_up"), ("p_dn", "spike_dn"), ("pd_up", "dir_up"), ("pd_dn", "dir_dn")):
                m = lgb.LGBMClassifier(**{**LGB, "n_estimators": 200}).fit(design(a, ALL), a[lab].astype(int))
                out[name][te] = m.predict_proba(design(b, ALL))[:, 1]
            # 급등·급락 때의 평균 움직임(줄마다, 그때까지의 자료)
            mu, md = a[a.spike_up == 1].groupby("key").y.mean(), a[a.spike_dn == 1].groupby("key").y.mean()
            out["m_up"][te] = b.key.map(mu).fillna(a[a.spike_up == 1].y.mean()).to_numpy()
            out["m_dn"][te] = b.key.map(md).fillna(a[a.spike_dn == 1].y.mean()).to_numpy()
    d = d.assign(**out)
    d["g8"] = (d.lgbm + d.ridge) / 2
    if t in ABLATE:
        d["g8s"] = d.p_up * d.m_up + d.p_dn * d.m_dn + (1 - d.p_up - d.p_dn).clip(lower=0) * d.g8
    # 걷는 창 오차 분위수: 그해 1월 1일 전에 정답이 나온 표본 밖 오차로
    err = d.y - d.g8
    for q in QS:
        d[f"q{int(q * 100):02d}"] = np.nan
    for y in YEARS:
        past = (d.known < pd.Timestamp(y, 1, 1)).to_numpy() & err.notna().to_numpy()
        te = year == y
        if past.sum() == 0 or te.sum() == 0:
            continue
        by = err[past].groupby(d.key[past])
        n = by.size()
        for q in QS:
            v = by.quantile(q)
            v[n < 150] = np.nan
            d.loc[te, f"q{int(q * 100):02d}"] = (d.g8[te] + d.key[te].map(v).astype(float)).to_numpy()
    keep = ["key", "cat", "kind", "date", "target", "now", "y", "known", "ma7", "ma30", "normal", "last_year", "season_half", "season_full", "lgbm", "ridge", "g8",
            "spike_up", "spike_dn", "dir_up", "dir_dn", *[c for c in d if c.startswith(("lgbm_no_", "p_", "pd_", "q")) or c == "g8s"]]
    d["ma7"], d["ma30"] = d.ma7 - d.now, d.ma30 - d.now
    return d[keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--targets", nargs="*", default=list(F.TARGETS))
    a = ap.parse_args()
    f = pd.read_parquet(a.out / "frame8.parquet")
    cut = spike_cut(f)
    cut.rename("cut").to_csv(a.out / "spike_cut.csv")
    parts = []
    for t in a.targets:
        p = run_target(f, t, cut)
        parts.append(p)
        print(t, len(p), p.g8.notna().sum(), flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(a.out / "pred8.parquet")
