"""10차 위험: 급등·급락 확률, 큰 오차가 날 날의 예고, 50·80·90% 예측 범위.

    python scripts/research/r10/risk10.py prob  --w <작업 폴더> --targets d7 d30 m1      # risk/<대상>.parquet (해마다 다시 배운 표본 밖 확률)
    python scripts/research/r10/risk10.py score --w <작업 폴더> --period dev|head        # <기간>10_spike.csv, _bigerr.csv, _cal.csv
    python scripts/research/r10/risk10.py band  --w <작업 폴더> --period dev|head        # bands10.parquet, <기간>10_range.csv

급등·급락: 줄마다 8차에서 정한 문턱(spike_cut)을 넘는 변화. 확률 = LightGBM 분류와 부류별 로지스틱의 로짓 평균. 9차와 달리 실전에서 비는 자료를 쓰지 않고 c10의 예상 변화를 특징에 더했다.
큰 오차: |정답 - c10|을 그 줄의 평소 오차로 나눈 크기를 맞히는 LightGBM(size). 급등락과는 다른 대상이다(예상된 급등은 큰 오차가 아니고, 예상만 급등이고 실제로 안 움직여도 큰 오차다).
범위: 가운데 값 p 둘레의 과거 표본 밖 오차를 그날의 크기(scale)로 나눈 분위수. 달마다 그때까지 공개된 정답으로 다시 구하고, 최근 12달 실제 포함률이 목표와 어긋난 만큼 분위수를 옮긴다.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import model10 as M
from score9 import MON, NAME, PERIOD, SPAN
from score7 import block_ci

warnings.filterwarnings("ignore")
CITY = ["c_move1", "c_move3", "c_lead", "c_lead7", "still", "range90", "volr"]
FIRST = 2016
LEVELS = {"50": 0.5, "80": 0.8, "90": 0.9}
PULL, YEARS = 40, 4
WIDE = 0.02  # 개발 기간의 포함률이 목표보다 2%p 낮아 그만큼 넓게 시작한다


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Risk:
    """한 대상의 급등·급락 확률과 오차 크기. a에는 표본 밖 c10이 있어야 한다. 과거 시험과 실전이 같이 쓴다."""

    def __init__(self, cols, cut: dict, threads: int = 1):
        self.cols, self.cut, self.threads = cols, cut, threads

    def x(self, d):
        x = d[self.cols].astype(float).copy()
        x["pred"], x["rel"] = d.c10.to_numpy(), d.c10.to_numpy() / d.key.map(self.cut).to_numpy(float)
        x["key"], x["cat"] = pd.Categorical(d.key, self.keys), pd.Categorical(d["cat"], self.cats)
        return x

    def lin(self, d):
        c = d.key.map(self.cut).to_numpy(float)
        z = np.column_stack([d.c10 / c, d.vol30 / c, d.U.fillna(0) / c, d.vs_ma7.fillna(0) / c, d.vs_ma30.fillna(0) / c, d.chg7.fillna(0) / c, d.norm_dev.fillna(0) / c]).clip(-6, 6)
        z = np.nan_to_num(np.column_stack([z, np.log(d.vol30.fillna(0.01).clip(lower=1e-3) / c)]))
        base = d.key.map(self.rate).fillna(0.1).to_numpy()
        return np.column_stack([z, logit(base)])

    def fit(self, a: pd.DataFrame):
        self.keys, self.cats = sorted(a.key.unique()), sorted(a["cat"].unique())
        par = {**M.M.LGB, "n_estimators": 180, "num_leaves": 15, "min_child_samples": 150, "max_bin": 63, "colsample_bytree": 0.5, "random_state": 10, "num_threads": self.threads}
        c, self.m = a.key.map(self.cut), {}
        for s, y in (("up", a.y > np.log1p(c)), ("dn", a.y < np.log1p(-c.clip(upper=0.9)))):
            self.rate = y.groupby(a.key).mean().to_dict()
            z = self.lin(a)
            self.m[s] = (lgb.LGBMClassifier(**par).fit(self.x(a), y.astype(int)).booster_, LogisticRegression(C=0.3, max_iter=400).fit(z, y.astype(int)), self.rate)
        err = (a.y - a.c10).abs()
        self.usual, self.all = err.groupby(a.key).mean().to_dict(), float(err.mean())
        self.m["size"] = lgb.LGBMRegressor(**{**par, "objective": "l2"}).fit(self.x(a), (err / a.key.map(self.usual)).clip(upper=8)).booster_
        return self

    def predict(self, b: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for s in ("up", "dn"):
            tree, line, self.rate = self.m[s]
            q = (logit(tree.predict(self.x(b))) + logit(line.predict_proba(self.lin(b))[:, 1])) / 2
            out[f"p_{s}"] = 1 / (1 + np.exp(-q))
        out["size"] = np.maximum(self.m["size"].predict(self.x(b)), 0.15)
        return pd.DataFrame(out, index=b.index)


def table(w: Path, t: str) -> pd.DataFrame:
    f = pd.read_parquet(w / "r10/frame10.parquet")
    d = M.table(f, t).merge(f[["key", "date", *CITY]], on=["key", "date"], how="left")
    p = pd.read_parquet(w / f"r10/walk/{t}.parquet", columns=["key", "date", *M.EXPERTS])
    p["c10"] = p[list(M.EXPERTS)].mean(axis=1).where(p.lgb.notna())
    return d.merge(p[["key", "date", "c10"]], on=["key", "date"], how="inner")


def prob(job) -> str:
    w, t = job
    cut = pd.read_csv(w / "r8/spike_cut.csv", index_col=0).cut.to_dict()
    d = table(w, t)
    d = d[d.key.isin(cut) & d.c10.notna()].reset_index(drop=True)
    parts = []
    for y in range(FIRST, d.date.dt.year.max() + 1):
        a, b = d[d.y.notna() & (d.known < pd.Timestamp(y, 1, 1))], d[d.date.dt.year == y]
        if len(a) > 5000 and len(b):
            parts.append(b[["key", "cat", "kind", "date", "target", "now", "y", "known", "c10"]].join(Risk([*M.COLS, *CITY], cut).fit(a).predict(b)))
    (w / "r10/risk").mkdir(exist_ok=True)
    pd.concat(parts).to_parquet(w / f"r10/risk/{t}.parquet")
    return t


def auc(y, s) -> float:
    y, r = np.asarray(y, bool), pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def blocks(d: pd.DataFrame) -> pd.Series:
    t = d.target.iat[0]
    return ((d.date + pd.Timedelta(days=SPAN[t])).dt.to_period("M") if t in SPAN else d.date.dt.to_period("M") + MON[t]).astype(str)


def score(w: Path, period: str) -> dict[str, pd.DataFrame]:
    lo, hi = PERIOD[period]
    cut = pd.read_csv(w / "r8/spike_cut.csv", index_col=0).cut
    old = pd.read_parquet(w / "r9/spike9.parquet", columns=["key", "date", "target", "p_up", "p_dn"]).rename(columns={"p_up": "o_up", "p_dn": "o_dn"})
    prob_, big, cal = [], [], []
    for p in sorted((w / "r10/risk").glob("*.parquet")):
        d = pd.read_parquet(p).merge(old, on=["key", "date", "target"], how="left").dropna(subset=["y"])
        d["block"] = blocks(d)
        d = d[(d.block >= lo) & (d.block <= hi)]
        t, c = p.stem, d.key.map(cut)
        d["up"], d["dn"] = d.y > np.log1p(c), d.y < np.log1p(-c.clip(upper=0.9))
        d["err"] = np.abs(np.expm1(d.c10 - d.y)) * 100
        for key, g in d.groupby("key"):
            if g.block.nunique() < 12 or len(g) < 200:
                continue
            for s in ("up", "dn"):
                y, q = g[s].to_numpy(), g[f"p_{s}"].to_numpy()
                r = {"key": key, "target": NAME[t], "side": s, "n": len(g), "rate_pct": y.mean() * 100, "event_months": g.block[y].nunique(), "auc": auc(y, q), "auc_r9": auc(y[g.o_up.notna()], g[f"o_{s}"].dropna()) if g.o_up.notna().any() else np.nan,
                     "skill": 1 - ((q - y) ** 2).mean() / max(y.mean() * (1 - y.mean()), 1e-9)}
                hot = q >= 0.5
                r |= {"alarm_n": int(hot.sum()), "precision_pct": y[hot].mean() * 100 if hot.any() else np.nan, "recall_pct": y[hot].sum() / max(y.sum(), 1) * 100, "false_alarm_pct": hot[~y].mean() * 100}
                prob_.append(r)
            top = g.err >= g.err.quantile(0.9)
            hot = g["size"] >= g["size"].quantile(0.9)
            big.append({"key": key, "target": NAME[t], "n": len(g), "auc_big_error": auc(top, g["size"]), "auc_by_spike_prob": auc(top, g.p_up + g.p_dn), "auc_by_vol": np.nan, "mape": g.err.mean(), "mape_hot10": g.err[hot].mean(), "mape_calm50": g.err[g["size"] <= g["size"].median()].mean(),
                        "spike_share_of_big_pct": (g.up | g.dn)[top].mean() * 100})
        for s in ("up", "dn"):
            for name, q in d.groupby(pd.cut(d[f"p_{s}"], [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True), observed=True):
                cal.append({"target": NAME[t], "side": s, "bin": str(name), "n": len(q), "mean_prob": q[f"p_{s}"].mean() * 100, "observed": q[s].mean() * 100})
    return {"spike": pd.DataFrame(prob_), "bigerr": pd.DataFrame(big), "cal": pd.DataFrame(cal)}


# ---------------------------------------------------------------- 범위
def scales(d: pd.DataFrame) -> pd.Series:
    """그날의 평소 움직임: 최근 20조사일 변화 크기와 지난 250조사일 평균의 기하평균 비."""
    usual = d.groupby("key").now.transform(lambda s: s.diff().abs().shift(1).rolling(250, min_periods=60).mean())
    recent = d.groupby("key").now.transform(lambda s: s.diff().abs().rolling(20, min_periods=8).mean())
    return np.sqrt(((recent + 0.002) / (usual + 0.002)).clip(0.25, 4)).fillna(1.0)


def quant(v: np.ndarray, q: float) -> float:
    """이미 늘어놓은(sorted) 값의 분위수."""
    i = q * (len(v) - 1)
    j = int(i)
    return float(v[j] + (i - j) * (v[min(j + 1, len(v) - 1)] - v[j]))


def sorted_z(past: pd.DataFrame) -> dict:
    """줄마다 (늘어놓은 z, 그 부류의 늘어놓은 z). past: key, cat, z."""
    cats = {c: np.sort(g.z.to_numpy()) for c, g in past.groupby("cat")}
    return {k: (np.sort(g.z.to_numpy()), cats[g["cat"].iat[0]]) for k, g in past.groupby("key")}


def cutoffs(z: dict, level: float, shift: dict | None = None) -> pd.DataFrame:
    """줄마다 (아래, 위) 분위수. 줄의 표본이 적으면 부류의 분위수 쪽으로 당긴다."""
    out = []
    for key, (own, cat) in z.items():
        lv = float(np.clip(level + WIDE + (shift or {}).get(key, 0.0), 0.3, 0.985))
        w = len(own) / (len(own) + PULL)
        out.append((key, *[w * quant(own, q) + (1 - w) * quant(cat, q) for q in ((1 - lv) / 2, (1 + lv) / 2)]))
    return pd.DataFrame(out, columns=["key", "lo", "hi"]).set_index("key")


def recent_shift(h: pd.DataFrame, level: float, gain: float = 1.0) -> dict:
    """최근 12달에 공개된 정답이 실제로 범위에 든 비율이 목표보다 낮으면 그만큼 넓히고 높으면 좁힌다. h: key, hit."""
    g = h.groupby("key").hit.agg(["mean", "size"])
    return (gain * (level - g["mean"]) * g["size"] / (g["size"] + 60)).clip(-0.15, 0.15).to_dict()


def bands(d: pd.DataFrame, first: str = "2017-01") -> pd.DataFrame:
    """d: key, cat, date, known, y, p, scale (한 대상). 달마다 분위수를 다시 구한다."""
    d = d.dropna(subset=["p"]).sort_values(["date", "key"]).reset_index(drop=True)
    d["z"] = (d.y - d.p) / d.scale
    m = d.date.dt.to_period("M")
    for lv in LEVELS:
        d[f"lo{lv}"], d[f"hi{lv}"] = np.nan, np.nan
    for mon in sorted(m[m >= first].unique()):
        start, te = mon.start_time, (m == mon).to_numpy()
        past = d[(d.known < start) & (d.date >= start - pd.DateOffset(years=YEARS)) & d.z.notna()]
        if past.date.nunique() < 120:
            continue
        rec = d[(d.known < start) & (d.known >= start - pd.DateOffset(months=12)) & d.y.notna()]
        zs = sorted_z(past)
        for lv, q in LEVELS.items():
            h = rec[rec[f"lo{lv}"].notna()]
            sh = recent_shift(h.assign(hit=(h.y >= h[f"lo{lv}"]) & (h.y <= h[f"hi{lv}"])), q) if len(h) else {}
            c = cutoffs(zs, q, sh)
            k = d.key[te]
            d.loc[te, f"lo{lv}"] = d.p[te] + k.map(c.lo).to_numpy() * d.scale[te]
            d.loc[te, f"hi{lv}"] = d.p[te] + k.map(c.hi).to_numpy() * d.scale[te]
    return d.drop(columns="z")


def coverage(d: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    d = d.dropna(subset=["y", "lo80"])
    d = d[(d.block >= lo) & (d.block <= hi)]
    rows = []
    for key, g in d.groupby("key"):
        if g.block.nunique() < 12 or len(g) < 60:
            continue
        r = {"key": key, "target": g.target.iat[0], "n": len(g), "months": g.block.nunique()}
        for lv, q in LEVELS.items():
            a, b, y = g[f"lo{lv}"], g[f"hi{lv}"], g.y
            r |= {f"cov{lv}": ((y >= a) & (y <= b)).mean() * 100, f"width{lv}_pct": (np.exp(b - g.p) - np.exp(a - g.p)).mean() * 100}
            al = 1 - q
            r[f"interval_score{lv}"] = ((b - a) + 2 / al * (a - y).clip(lower=0) + 2 / al * (y - b).clip(lower=0)).mean() * 100
        rows.append(r)
    return pd.DataFrame(rows)


def band_job(job) -> pd.DataFrame:
    space, t, d, scale = job
    if space == "pool":
        d["scale"] = d.vol if scale == "vol" else d.vol * np.sqrt(d["size"].fillna(1.0))
    return bands(d).assign(space=space, target=t)


def band(w: Path, period: str, scale: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """가운데 값은 final10. 기존 품목의 월 예측은 old_rows 줄(발행일 하루 단위), 나머지는 조사일 줄."""
    import score10 as C

    ch = pd.read_csv(HERE / "choice10.csv")
    e = pd.read_parquet(w / "r10/pred10.parquet") if (w / "r10/pred10.parquet").exists() and period == "head" else C.load(w)
    if period == "dev":
        e = e[e.date < "2022-01-01"]
    jobs = []
    pick = ch[ch.space == "pool"].set_index(["key", "target"]).final
    for t, d in e[e.target.isin(NAME)].groupby("target"):
        d = d.sort_values(["key", "date"]).reset_index(drop=True)
        d["vol"] = scales(d)
        name = d.key.map(lambda k, t=t: pick.get((k, NAME[t]), "c10"))
        d["p"] = np.select([name == c for c in ("g10", "p10", "season_half")], [d.g10, d.p10, d.season_half], d.c10)
        r = w / f"r10/risk/{t}.parquet"
        d = d.merge(pd.read_parquet(r, columns=["key", "date", "size"]), on=["key", "date"], how="left") if r.exists() else d.assign(size=1.0)
        d["block"] = blocks(d)
        jobs.append(("pool", NAME[t], d[["key", "cat", "date", "known", "y", "p", "vol", "size", "block", "now"]], scale))
    o = C.old_rows(w, e)
    o = o[o.name.isin(["NM", "M3", "M6"])]
    pick = ch[ch.space == "old"].set_index(["key", "target"]).final
    for n, d in o.groupby("name"):
        d = d.reset_index(drop=True)
        nm = d["item"].map(lambda k, n=n: pick.get((k, n), "o10"))
        d["p"] = np.select([nm == c for c in ("o10", "g10", "p10", "c10", "last")], [d[c] for c in ("o10", "g10", "p10", "c10", "last")], d.base)
        d = d.assign(key=d["item"], cat="old", y=d.actual, known=pd.PeriodIndex(d.goal, freq="M").end_time.normalize() + pd.Timedelta(days=4), scale=1.0, now=0.0)
        if period == "dev":
            d.loc[d.block > "2021-12", "y"] = np.nan
        jobs.append(("old", n, d[["key", "cat", "date", "known", "y", "p", "scale", "block", "now"]], scale))
    with ProcessPoolExecutor(3) as ex:
        b = pd.concat(ex.map(band_job, jobs), ignore_index=True)
    lo, hi = PERIOD[period]
    c = pd.concat([coverage(g, lo, hi).assign(space=s) for (s, _), g in b.groupby(["space", "target"])], ignore_index=True)
    return b, c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prob", "score", "band"))
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), default="dev")
    ap.add_argument("--targets", nargs="*", default=["d7", "d30", "m1"])
    ap.add_argument("--scale", choices=("vol", "size"), default="vol")
    a = ap.parse_args()
    out = a.w / "r10"
    if a.cmd == "prob":
        with ProcessPoolExecutor(3) as ex:
            print(list(ex.map(prob, [(a.w, t) for t in a.targets])))
    elif a.cmd == "score":
        for n, t in score(a.w, a.period).items():
            t.round(4).to_csv(out / f"{a.period}10_{n}.csv", index=False)
            print(n, len(t))
            if n == "spike":
                print(t.groupby(["target", "side"])[["auc", "auc_r9", "skill", "precision_pct", "recall_pct", "false_alarm_pct"]].median().round(3).to_string())
            if n == "bigerr":
                print(t.groupby("target")[["auc_big_error", "auc_by_spike_prob", "mape", "mape_hot10", "mape_calm50", "spike_share_of_big_pct"]].median().round(3).to_string())
    else:
        b, c = band(a.w, a.period, a.scale)
        if a.period == "head":
            b.to_parquet(out / "bands10.parquet")
        c.round(3).to_csv(out / f"{a.period}10_range{'' if a.period == 'head' else '_' + a.scale}.csv", index=False)
        c["ok"] = c.cov80.between(75, 85) * 100
        print(a.scale, c.groupby(["space", "target"])[["cov50", "cov80", "cov90", "width80_pct", "interval_score80", "ok"]].mean().round(1).to_string(), "\n전체 75~85% 칸", round(c.ok.mean(), 1))
