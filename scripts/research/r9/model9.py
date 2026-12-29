"""9차 전문가 모델: 해마다 1월 1일에 그때까지 정답이 공개된 줄만으로 다시 배운다(2014년부터, 결합 가중치를 배우려고 8차보다 세 해 먼저 시작).

    OMP_NUM_THREADS=4 python scripts/research/r9/model9.py --work out/r9 [--targets d7 m1] [--last 2021]   # experts9.parquet

모두 now 대비 로그 변화를 맞힌다.
  lgb0   8차 특징만 준 LightGBM(L1). 8차와 같은 설정
  lgbs   같은 특징, 정답을 줄·대상의 평소 움직임 크기로 나눠 배운 것(변동 작은 품목이 묻히지 않게)
  lgbn   lgbs + 9차 새 특징(경매 선행, 농업관측 전망, 시계열 AI)
  lgbn_no_<묶음>  새 특징 묶음을 하나씩 뺀 것(기여도)
  rid    부류별 가변수를 준 전역 릿지 + 새 특징
  krid   품목별 릿지(품목마다 따로 배움)
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import ClassVar

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent.parent / "r8"))
import model8 as M

warnings.filterwarnings("ignore", category=RuntimeWarning)
TARGETS = ("d1", "d3", "d7", "d14", "d30", "a7", "a30", "m0", "m1", "m2", "m3", "m6", "m12")
NEW = {
    "auction": ["au_gap3", "au_gap7", "au_chg3", "au_chg7", "au_cnt7"],
    "outlook": ["kr_age", "kr_dprev", "kr_dly", "kr_ship0", "kr_ship1", "kr_imp0", "kr_ship_t", "kr_imp_t"],
    "volume": ["vo_yoy7", "vo_yoy28", "vo_trend", "vo_price_gap3", "vo_price_gap7"],
    "arrive": ["vo_fc_w", "vo_fc_m"],
    "fm": ["fm_t", "fm_7", "fm_30"],
}
NEWCOLS = [c for g in NEW.values() for c in g]
FIRST, START, LEAST = 2014, "2011-01-01", 150
KCOLS = ["U", "vs_ma7", "vs_ma30", "chg7", "chg30", "yoy", "norm_dev", "mtd_gap", "N_gap", "au_gap3", "au_gap7", "kr_imp_t", "kr_ship_t", "vo_price_gap3", "vo_yoy28", "fm_t"]
SIMPLE = ["ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
ABLATE, ABLATE_FROM = ("d7", "d30", "m1", "m3"), 2019  # 물량과 경매가 2018년부터라 그 전에는 뺀 모델이 같다


def table(f: pd.DataFrame, t: str) -> pd.DataFrame:
    base = [c for c in M.ALL if c in f and c not in ("U", "N_gap", "L_gap")]
    d = f[["key", "cat", "kind", "date", "now", "ma7", "ma30", *base]].copy()
    d["U"], d["N_gap"], d["L_gap"] = f[f"U_{t}"], f[f"N_{t}"] - f.now, f[f"L_{t}"] - f.now
    d["y"], d["known"], d["target"] = f[f"y_{t}"] - f.now, f[f"known_{t}"], t
    d["normal"], d["last_year"] = d.N_gap, d.L_gap
    d["season_half"], d["season_full"] = d.ma7 - d.now + 0.5 * d.U.fillna(0), d.ma7 - d.now + d.U.fillna(0)
    d["ma7"], d["ma30"] = d.ma7 - d.now, d.ma30 - d.now
    for c in NEWCOLS:
        d[c] = np.nan
    for c in [*NEW["auction"], *NEW["outlook"][:6], *NEW["volume"], *NEW["arrive"]]:
        if c in f:
            d[c] = f[c]
    for c, src in (("kr_ship_t", f"kr_ship_t_{t}"), ("kr_imp_t", f"kr_imp_t_{t}"), ("fm_t", f"fm_{t}"), ("fm_7", "fm_d7"), ("fm_30", "fm_d30")):
        if src in f:
            d[c] = f[src]
    return d[d.date >= START].reset_index(drop=True)


class GlobalRidge:
    """부류마다 계절·선행 신호의 반영 정도를 달리한 릿지. 정답은 평소 움직임으로 나눈 값."""

    INTER: ClassVar[list[str]] = ["U", "vo_price_gap3", "vo_yoy28", "vo_fc_m", "au_gap7", "au_gap3", "kr_imp_t", "kr_ship_t", "fm_t", "vs_ma30", "chg7"]

    def fit(self, d, cols, y):
        self.cols, x = cols, d[cols]
        self.mu, self.sd = x.mean(), x.std().replace(0, 1)
        self.cats = sorted(d["cat"].unique())
        lo, hi = y.quantile([0.01, 0.99])
        self.m = Ridge(alpha=30.0).fit(self.x(d), y.clip(lo, hi))
        return self

    def x(self, d):
        z = ((d[self.cols] - self.mu) / self.sd).clip(-5, 5)
        miss = d[[c for c in ("U", "yoy", "norm_dev", "chg30", "mid_gap", "au_gap7", "kr_imp_t", "fm_t") if c in self.cols]].isna().to_numpy().astype(float)
        z = z.fillna(0)
        dum = np.column_stack([(d["cat"] == c).to_numpy().astype(float) for c in self.cats])
        inter = [z[c].to_numpy()[:, None] * dum for c in self.INTER if c in self.cols]
        return np.column_stack([z.to_numpy(), miss, dum, *inter])

    def predict(self, d):
        return self.m.predict(self.x(d))


def key_ridge(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.full(len(b), np.nan)
    groups = {k: g for k, g in a.groupby("key")}
    for key, pos in b.reset_index(drop=True).groupby("key").groups.items():
        g = groups.get(key)
        if g is None or len(g) < LEAST or g.date.dt.year.nunique() < 3:
            continue
        use = [c for c in cols if g[c].notna().mean() > 0.3]
        x, q = g[use], b.iloc[pos][use]
        mu, sd = x.mean(), x.std().replace(0, 1)
        lo, hi = g.y.quantile([0.02, 0.98])
        fill = lambda v, mu=mu, sd=sd: ((v - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
        m = Ridge(alpha=max(20.0, 0.05 * len(g))).fit(fill(x), g.y.clip(lo, hi))
        out[pos] = m.predict(fill(q))
    return out


def scale_of(a: pd.DataFrame, keys: pd.Series) -> np.ndarray:
    """줄마다 이 대상에서 평소 움직이는 크기(배우는 줄의 절댓값 평균). 짧은 줄은 부류 평균과 섞는다."""
    g = a.assign(ab=a.y.abs()).groupby("key").ab
    s, n = g.mean(), g.size()
    allm = a.y.abs().mean()
    s = (s * n + allm * 100) / (n + 100)
    return keys.map(s).fillna(allm).clip(lower=0.005).to_numpy()


def run_target(f: pd.DataFrame, t: str, last: int, seed: int = 9, ablate: bool = True) -> pd.DataFrame:
    d = table(f, t)
    names = ["lgbs", "lgbn", "rid", "krid", *(["lgb0"] if ablate and t in ABLATE else []), *([f"lgbn_no_{g}" for g in NEW] if ablate and t in ABLATE else [])]
    out = {c: np.full(len(d), np.nan) for c in names}
    year = d.date.dt.year.to_numpy()
    par = {**M.LGB, "random_state": seed, "max_bin": 63, "num_threads": 4}  # 다른 계산과 함께 돌리면 스레드 다툼으로 수십 배 느려진다
    full = [*M.ALL, *NEWCOLS]
    has_y, known = d.y.notna().to_numpy(), d.known.to_numpy()
    for y in range(FIRST, last + 1):
        tr, te = has_y & (known < np.datetime64(f"{y}-01-01")), year == y
        if te.sum() == 0 or tr.sum() < 3000:
            continue
        a, b = d[tr], d[te]
        sa, sb = scale_of(a, a.key), scale_of(a, b.key)
        fit = lambda cols, yy, w=None, a=a, b=b: lgb.LGBMRegressor(objective="l1", **par).fit(M.design(a, cols), yy, sample_weight=w).predict(M.design(b, cols))
        if "lgb0" in out:
            out["lgb0"][te] = fit(M.ALL, a.y)
        out["lgbs"][te] = fit(M.ALL, a.y / sa) * sb
        out["lgbn"][te] = fit(full, a.y / sa) * sb
        out["rid"][te] = GlobalRidge().fit(a, full, a.y / sa).predict(b) * sb
        out["krid"][te] = key_ridge(a, b, KCOLS)
        for g, cols in NEW.items():
            if f"lgbn_no_{g}" in out and y >= ABLATE_FROM:
                out[f"lgbn_no_{g}"][te] = fit([c for c in full if c not in cols], a.y / sa) * sb
    keep = ["key", "cat", "kind", "date", "target", "now", "y", "known", *SIMPLE, "fm_t", "kr_imp_t", "kr_ship_t"]
    return d[keep].assign(**out)[lambda q: q.date.dt.year >= FIRST]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--last", type=int, default=2026)
    ap.add_argument("--name", default="experts9")
    a = ap.parse_args()
    f = pd.read_parquet(a.work / "frame9.parquet")
    if a.last < 2026:
        f = f[f.date < f"{a.last + 1}-01-01"]
    (a.work / a.name).mkdir(exist_ok=True)  # 대상마다 따로 저장해 끊겨도 이어서 돈다
    for t in a.targets:
        path = a.work / a.name / f"{t}.parquet"
        if not path.exists():
            run_target(f, t, a.last).to_parquet(path)
        print(t, flush=True)
    if all((a.work / a.name / f"{t}.parquet").exists() for t in TARGETS):
        pd.concat([pd.read_parquet(a.work / a.name / f"{t}.parquet") for t in TARGETS], ignore_index=True).to_parquet(a.work / f"{a.name}.parquet")
