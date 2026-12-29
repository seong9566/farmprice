"""10차 핵심 모델: 도매가·경락가·달력만으로 만든 특징표(frame10)에서 now 대비 로그 변화를 맞힌다. 해마다 1월 1일에 그때까지 공개된 정답으로만 다시 배운다.

    OMP_NUM_THREADS=1 python scripts/research/r10/model10.py walk --work out/r10 --targets d7 [--every 3]    # walk/<대상>.parquet (과거 시험)
    python scripts/research/r10/model10.py fit --work out/r10 --asof 2026-12-29                             # models/<대상>.joblib (실전용, 같은 함수)

  lgb   LightGBM(L1), 정답을 줄·대상의 평소 움직임으로 나눠 배움        lgbr  잎이 적고 규제가 센 LightGBM
  rid   부류별 가변수를 준 전역 릿지          krid  품목별 릿지
  grp   한우·돼지만으로 배운 LightGBM(축산에만 값이 있음)
  c10   = 위 넷의 단순 평균(개발 기간에서 정함)
과거 시험(walk)과 실전(fit → predict)은 같은 Bundle 클래스를 쓴다. 따로 짠 계산이 없다.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8")]
import model8 as M
from model9 import LEAST, scale_of

warnings.filterwarnings("ignore")
TARGETS = ("d1", "d3", "d7", "d14", "d30", "d37", "d45", "a7", "a30", "m0", "m1", "m2", "m3", "m6", "m12")
COLS = [c for c in M.ALL if not c.startswith("w_")]  # 기상은 실전 기준일에 비어 있어 뺐다
KCOLS = ["U", "vs_ma7", "vs_ma30", "chg7", "chg30", "yoy", "norm_dev", "mtd_gap", "N_gap"]
SIMPLE = ["ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
EXPERTS = ("lgb", "lgbr", "rid", "krid")  # ExtraTrees(et)는 개발 기간에서 결합에 보태는 것이 없어 뺐다
GROUP = "live"  # 축산(한우·돼지)만으로 배우는 전문가 grp의 부류. 나머지 품목에는 값이 없다
START, FIRST = "2011-01-01", 2014
PAR = {**M.LGB, "objective": "l1", "random_state": 10, "max_bin": 63}


def table(f: pd.DataFrame, t: str) -> pd.DataFrame:
    d = f[["key", "cat", "kind", "date", "now", "ma7", "ma30", *[c for c in COLS if c in f and c not in ("U", "N_gap", "L_gap")]]].copy()
    d["U"], d["N_gap"], d["L_gap"] = f[f"U_{t}"], f[f"N_{t}"] - f.now, f[f"L_{t}"] - f.now
    d["y"], d["known"], d["target"] = f[f"y_{t}"] - f.now, f[f"known_{t}"], t
    d["normal"], d["last_year"] = d.N_gap, d.L_gap
    d["season_half"], d["season_full"] = d.ma7 - d.now + 0.5 * d.U.fillna(0), d.ma7 - d.now + d.U.fillna(0)
    d["ma7"], d["ma30"] = d.ma7 - d.now, d.ma30 - d.now
    return d[d.date >= START].reset_index(drop=True)


class Scaled:
    """표준화 + 빈 값 0 + 부류 가변수(계절·추세 신호의 반영을 부류마다 다르게) + 릿지."""

    INTER = ("U", "vs_ma30", "chg7")
    MISS = ("U", "yoy", "norm_dev", "chg30", "mid_gap")

    def fit(self, a, y):
        x = a[COLS]
        self.mu, self.sd, self.cats = x.mean(), x.std().replace(0, 1).fillna(1), sorted(a["cat"].unique())
        lo, hi = y.quantile([0.01, 0.99])
        self.m = Ridge(alpha=30.0).fit(self.x(a), y.clip(lo, hi))
        return self

    def x(self, d):
        z = ((d[COLS] - self.mu) / self.sd).clip(-5, 5)
        miss = d[list(self.MISS)].isna().to_numpy(float)
        dum = np.column_stack([(d["cat"] == c).to_numpy(float) for c in self.cats])
        z = z.fillna(0)
        return np.column_stack([z.to_numpy(), miss, dum, *[z[c].to_numpy()[:, None] * dum for c in self.INTER]])

    def predict(self, d):
        return self.m.predict(self.x(d))


class KeyRidge:
    def fit(self, a):
        self.par = {}
        for key, g in a.groupby("key"):
            if len(g) < LEAST or g.date.dt.year.nunique() < 3:
                continue
            use = [c for c in KCOLS if g[c].notna().mean() > 0.3]
            mu, sd = g[use].mean(), g[use].std().replace(0, 1)
            lo, hi = g.y.quantile([0.02, 0.98])
            z = ((g[use] - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
            m = Ridge(alpha=max(20.0, 0.05 * len(g))).fit(z, g.y.clip(lo, hi))
            self.par[key] = (use, mu.to_numpy(), sd.to_numpy(), m.coef_, m.intercept_)
        return self

    def predict(self, b):
        out = np.full(len(b), np.nan)
        for key, pos in b.reset_index(drop=True).groupby("key").groups.items():
            if key in self.par:
                use, mu, sd, w, c = self.par[key]
                out[pos] = np.nan_to_num(np.clip((b.iloc[pos][use].to_numpy(float) - mu) / sd, -4, 4)) @ w + c
        return out


class Bundle:
    """한 대상의 전문가 모델. fit에 준 줄만 배운다."""

    def __init__(self, target: str, threads: int = 1, experts=EXPERTS):
        self.target, self.threads, self.experts = target, threads, experts

    def fit(self, a: pd.DataFrame) -> Bundle:
        a = a.reset_index(drop=True)
        self.keys, self.cats = sorted(a.key.unique()), sorted(a["cat"].unique())
        ab = a.assign(ab=a.y.abs()).groupby("key").ab
        self.all = float(a.y.abs().mean())
        self.scale = ((ab.mean() * ab.size() + self.all * 100) / (ab.size() + 100)).to_dict()
        s = self.size(a)
        y, self.m = a.y / s, {}
        n = {"num_threads": self.threads}
        if "lgb" in self.experts:
            self.m["lgb"] = lgb.LGBMRegressor(**PAR, **n).fit(self.x(a), y).booster_
        if "lgbr" in self.experts:
            self.m["lgbr"] = lgb.LGBMRegressor(**{**PAR, "num_leaves": 15, "min_child_samples": 200, "colsample_bytree": 0.5, "n_estimators": 500}, **n).fit(self.x(a), y).booster_
        if "grp" in self.experts:
            i = (a["cat"] == GROUP).to_numpy()
            self.m["grp"] = lgb.LGBMRegressor(**{**PAR, "num_leaves": 15, "min_child_samples": 40}, **n).fit(self.x(a[i]), y[i]).booster_ if i.sum() >= 1000 else None
        if "et" in self.experts:
            self.m["et"] = ExtraTreesRegressor(150, min_samples_leaf=20, max_features=0.4, n_jobs=self.threads, random_state=10, max_samples=0.4, bootstrap=True).fit(self.dense(a), y.clip(-4, 4))
        if "rid" in self.experts:
            self.m["rid"] = Scaled().fit(a, y)
        if "krid" in self.experts:
            self.m["krid"] = KeyRidge().fit(a)
        self.trained_rows, self.trained_until = len(a), str(a.known.max().date())
        return self

    def size(self, d):
        return d.key.map(self.scale).fillna(self.all).clip(lower=0.005).to_numpy()

    def x(self, d):
        x = d[COLS].astype(float).copy()
        x["key"], x["cat"] = pd.Categorical(d.key, self.keys), pd.Categorical(d["cat"], self.cats)
        return x

    def dense(self, d):
        return np.nan_to_num(np.column_stack([d[COLS].to_numpy(float), *[(d["cat"] == c).to_numpy(float) for c in self.cats]])).astype(np.float32)

    def predict(self, b: pd.DataFrame) -> pd.DataFrame:
        s, out = self.size(b), {}
        for n, m in self.m.items():
            if n == "grp":
                live = (b["cat"] == GROUP).to_numpy()
                out[n] = np.where(live, m.predict(self.x(b)) * s, np.nan) if m is not None else np.nan
                continue
            out[n] = m.predict(b) if n == "krid" else m.predict(self.dense(b) if n == "et" else b if n == "rid" else self.x(b)) * s
        return pd.DataFrame(out, index=b.index)


def walk(d: pd.DataFrame, t: str, every: int = 12, first: int = FIRST, experts=EXPERTS, last: pd.Timestamp | None = None) -> pd.DataFrame:
    parts, start, end = [], pd.Timestamp(first, 1, 1), last or d.date.max()
    while start <= end:
        nxt = start + pd.DateOffset(months=every)
        a, b = d[d.y.notna() & (d.known < start)], d[(d.date >= start) & (d.date < nxt)]
        if len(a) >= (1000 if experts == ("grp",) else 3000) and len(b):
            parts.append(b.join(Bundle(t, experts=experts).fit(a).predict(b)))
        start = nxt
    keep = ["key", "cat", "kind", "date", "target", "now", "y", "known", *SIMPLE, *experts]
    return pd.concat(parts)[keep].reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("walk", "fit"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--every", type=int, default=12, help="다시 배우는 간격(달)")
    ap.add_argument("--last", default=None)
    ap.add_argument("--asof")
    ap.add_argument("--name", default="walk")
    ap.add_argument("--experts", nargs="*")
    a = ap.parse_args()
    f = pd.read_parquet(a.work / "frame10.parquet")
    if a.last:
        f = f[f.date <= a.last]
    (a.work / a.name).mkdir(exist_ok=True)
    for t in a.targets:
        d = table(f, t)
        if a.cmd == "walk":
            walk(d[d["cat"] == GROUP] if a.experts == ["grp"] else d, t, a.every, experts=tuple(a.experts or EXPERTS)).to_parquet(a.work / a.name / f"{t}.parquet")
        else:
            asof = pd.Timestamp(a.asof)
            joblib.dump(Bundle(t, threads=4, experts=(*EXPERTS, "grp")).fit(d[d.y.notna() & (d.known < asof)]), a.work / a.name / f"{t}.joblib", compress=3)
        print(t, flush=True)
