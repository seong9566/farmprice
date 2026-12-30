"""9차 채점: 신규 품목 풀과 기존 일곱 품목을 8차까지의 최고 값과 같은 줄에서 견준다.

    python scripts/research/r9/score9.py --work out/r9 --r8 out/r8 --period dev     # 개발 기간만
    python scripts/research/r9/score9.py --work out/r9 --r8 out/r8 --period head    # 계획을 커밋한 뒤 한 번

만드는 파일: <기간>_pool.csv(신규·품종별 줄), <기간>_pool_methods.csv, <기간>_old.csv(기존 품목), <기간>_old_methods.csv, <기간>_ablation.csv, choice9.csv(개발 기간만)
R1~R8 최고(best)는 그 칸에서 정답을 본 뒤 가장 낮았던 8차까지의 값이다(9차에 불리한 비교).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import old8 as O
import score7 as S
import stack9 as K

SPAN = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "a7": 7, "a30": 30}
MON = {"m0": 0, "m1": 1, "m2": 2, "m3": 3, "m6": 6, "m12": 12}
NAME = {"d1": "D1", "d3": "D3", "d7": "D7", "d14": "D14", "d30": "D30", "a7": "A7", "a30": "A30", "m0": "CM", "m1": "NM", "m2": "M2", "m3": "M3", "m6": "M6", "m12": "M12"}
PERIOD = {"head": ("2022-01", "2026-11"), "dev": ("2017-01", "2021-12")}
DAYS = (5, 10, 15, 20, 23, 25)
SIMPLE = ["now", "ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
R8 = ["g8", "g8s", "lgbm", "ridge"]
MEAN = ["lgbs", "lgbn", "krid", "rid"]  # 주 후보 r9의 바탕 = 이 넷의 단순 평균(primary 참조)
LONG = ("m2", "m3", "m6", "m12")


def ape(p, y) -> np.ndarray:
    return np.abs(np.exp(np.asarray(p, float) - np.asarray(y, float)) - 1) * 100


def add_t9(t: pd.DataFrame) -> pd.DataFrame:
    """전환 모델 t9 = t8과 그 품종 평년 같은 달의 로그 평균(trans9.py)."""
    return t.assign(t9=np.where(t.N.notna(), (t.t8 + t.N) / 2, t.t8))


def primary(g: pd.DataFrame) -> np.ndarray:
    """주 후보 r9(한 대상의 줄 전부). 단순 평균이고, 두 달 뒤부터는 지난 5년 성적으로 무게를 준 결합(단순 기준 일곱과 전문가 모델)과 다시 반씩 섞는다."""
    mean = g[MEAN].mean(axis=1).where(g.lgbs.notna())
    if g.target.iat[0] not in LONG:
        return mean.to_numpy()
    x = g[[*SIMPLE, *MEAN]].assign(now=0.0, r9=mean)
    err = pd.DataFrame(np.abs(np.exp(x.sub(g.y, axis=0)) - 1), g.index)
    out, year = mean.copy(), g.date.dt.year
    for y in range(2017, int(year.max()) + 1):
        past = (g.known < pd.Timestamp(y, 1, 1)) & (g.date >= pd.Timestamp(y - 5, 1, 1)) & g.y.notna() & mean.notna()
        te = (year == y) & mean.notna()
        if not past.any() or not te.any():
            continue
        m = err[past].groupby(g.key[past]).mean()
        w = np.exp(-8 * np.log(m.div(m.r9, axis=0))).reindex(g.key[te]).fillna(0).to_numpy()
        v = x[te].to_numpy()
        w = np.where(np.isfinite(v), w, 0)
        tot = w.sum(axis=1)
        out[te] = np.where(tot > 0, (mean[te] + (w * np.nan_to_num(v)).sum(axis=1) / np.where(tot > 0, tot, 1)) / 2, mean[te])
    return out.to_numpy()


def combine(e: pd.DataFrame) -> pd.DataFrame:
    """주 후보와 보조 후보. krid가 없는 짧은 줄은 있는 것끼리 평균한다."""
    parts = []
    for _, g in e.groupby("target", sort=False):
        g = K.fit_predict(g, name="r9w")[0].drop(columns="zero")
        parts.append(g.assign(r9=primary(g), r9m=g[MEAN].mean(axis=1).where(g.lgbs.notna()), r9f=g[[*MEAN, "fm_t"]].mean(axis=1).where(g.lgbs.notna())))
    return pd.concat(parts, ignore_index=True)


def views(g: pd.DataFrame, target: str) -> dict[str, pd.DataFrame]:
    if target not in ("m1", "m2", "m3", "m6", "m12"):
        return {"all": g}
    month = g.date.dt.to_period("M")
    last = g[g.date == g.groupby(month).date.transform("max")]
    d23 = g[(g.date.dt.day <= 23) & (g.date.dt.day >= 19)]
    out = {"all": g, "d23": d23[d23.date == d23.groupby(d23.date.dt.to_period("M")).date.transform("max")], "eom": last}
    if target == "m1":
        out["first"] = g[g.date == g.groupby(month).date.transform("min")]
        for d in DAYS:
            c = g[(g.date.dt.day <= d) & (g.date.dt.day >= d - 4)]
            out[f"d{d}"] = c[c.date == c.groupby(c.date.dt.to_period("M")).date.transform("max")]
    return out


def long_ci(block: pd.Series, gain: np.ndarray, size: int = 6) -> tuple[float, float]:
    """겹치는 긴 기간용: 잇따른 여섯 달을 한 묶음으로 뽑는 구간."""
    s = pd.DataFrame({"b": block.to_numpy(), "g": gain}).groupby("b").g.agg(["sum", "size"]).sort_index()
    n = len(s)
    if n < 2 * size:
        return np.nan, np.nan
    rng = np.random.default_rng(9)
    start = rng.integers(0, n, (2000, int(np.ceil(n / size))))
    at = ((start[:, :, None] + np.arange(size)) % n).reshape(2000, -1)[:, :n]
    m = s["sum"].to_numpy()[at].sum(axis=1) / s["size"].to_numpy()[at].sum(axis=1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def judge(c: pd.DataFrame, cand: str, best: str) -> dict:
    """c에는 두 방법과 정답(y)이 모두 있다. 로그 값."""
    e, b = ape(c[cand], c.y), ape(c[best], c.y)
    lo, hi = S.block_ci(c.block.to_numpy(), e - b)
    lo6, hi6 = long_ci(c.block, e - b)
    won = pd.Series(e - b, c.index).groupby(c.block.str[:4]).mean() < 0
    top = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()
    rel = 1 - e.mean() / b.mean()
    ok = rel > 0.01 and hi < 0 and won.sum() * 2 > len(won)
    lv, lp = np.exp(c.y + c.now_level), np.exp(c[cand] + c.now_level)
    up = c[cand] - c.now
    return {"n": len(c), "blocks": c.block.nunique(), "best_mape": b.mean(), "r9_mape": e.mean(), "gain_pp": b.mean() - e.mean(), "gain_pct": rel * 100, "ci_low": lo, "ci_high": hi, "ci6_low": lo6, "ci6_high": hi6,
            "p": S.block_p(c.block.to_numpy(), e - b), "years_won": int(won.sum()), "years": len(won), "median_ape": np.median(e), "best_median": np.median(b), "top10": top(e), "best_top10": top(b),
            "mae": np.abs(lp - lv).mean(), "rmse": float(np.sqrt(((lp - lv) ** 2).mean())), "wape": np.abs(lp - lv).sum() / lv.sum() * 100, "direction_hit": (np.sign(up) == np.sign(c.y - c.now)).mean() * 100 if c.now.notna().all() else np.nan,
            "decision": "CONFIRMED" if ok else "TIE" if abs(rel) <= 0.01 else "BETTER" if rel > 0 else "WORSE"}


def pool(e: pd.DataFrame, p8: pd.DataFrame, period: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lo, hi = PERIOD[period]
    e = e.merge(p8, on=["key", "date", "target"], how="left")
    e["now_level"], e["now"] = e["now"], 0.0
    day = e.target.map(SPAN)
    end = (e.date + pd.to_timedelta(day.fillna(0), unit="D")).dt.to_period("M")
    ahead = e.target.map(MON).fillna(0).astype(int)
    e["block"] = pd.PeriodIndex.from_ordinals(end.dt.year.to_numpy() * 12 + end.dt.month.to_numpy() - 1 + ahead.to_numpy() - 1970 * 12, freq="M").astype(str)
    e = e[(e.block >= lo) & (e.block <= hi) & e.y.notna() & e.r9.notna()]
    rows, meth, abl = [], [], []
    for (key, t), g in e.groupby(["key", "target"], sort=False):
        for view, q in views(g, t).items():
            if len(q) < 20 or q.block.nunique() < 8:
                continue
            tag = {"key": key, "kind": q.kind.iat[0], "target": NAME[t], "view": view}
            cands = [c for c in [*SIMPLE, *R8, "krid", "lgb0", "lgbs", "lgbn", "rid", "fm_t", "kr_imp_t", "r9", "r9m", "r9w", "r9f"] if q[c].notna().mean() > 0.9]
            m = {c: ape(q[c], q.y)[q[c].notna().to_numpy()].mean() for c in cands}
            meth += [{**tag, "method": c, "mape": v} for c, v in m.items()]
            base = [c for c in [*SIMPLE, *R8] if c in m]
            c = q.dropna(subset=[*base, "r9"])
            if len(c) < 20:
                continue
            mc = {b: ape(c[b], c.y).mean() for b in base}
            best = min(mc, key=mc.get)
            simple = min((b for b in mc if b in SIMPLE), key=mc.get)
            j = judge(c, "r9", best)
            rows.append({**tag, "best": best, **j, "simple": simple, "simple_mape": mc[simple], "g8_mape": mc.get("g8", np.nan), "krid_mape": ape(c.krid.fillna(c.r9), c.y).mean(),
                         "r9w_mape": ape(c.r9w.fillna(c.r9), c.y).mean(), "r9f_mape": ape(c.r9f, c.y).mean(), "r9m_mape": ape(c.r9m, c.y).mean()})
        cols = [c for c in g if c.startswith("lgbn_no_") and g[c].notna().any()]
        if cols and len(g) >= 100:
            for c in cols:
                d = ape(g.lgbn, g.y) - ape(g[c], g.y)
                l, h = S.block_ci(g.block.to_numpy(), d)
                abl.append({"key": key, "cat": g["cat"].iat[0], "target": NAME[t], "group": c[8:], "with": ape(g.lgbn, g.y).mean(), "without": ape(g[c], g.y).mean(), "diff_pp": d.mean(), "ci_low": l, "ci_high": h,
                            "p": S.block_p(g.block.to_numpy(), d)})
    r = pd.DataFrame(rows)
    if len(r):
        name = r.key + "|" + r.target + "|" + r["view"]
        main = ((r["view"] == "all") & r.target.isin(["D7", "D30", "M3", "M6"])) | ((r["view"] == "d23") & (r.target == "NM"))
        r["holm_p"] = name.map(S.holm(dict(zip(name[main], r.p[main]))))
    return r, pd.DataFrame(meth), pd.DataFrame(abl)


def old_items(e: pd.DataFrame, r8: Path, period: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """기존 품목: 8차의 개별 예측 표(old_day, old_mon)에 9차 값을 같은 규칙으로 붙인다. 9차 값이 없는 줄은 기존 최고 값(prior)을 쓴다."""
    side = "head" if period == "head" else "other"
    q = e[["key", "date", "target", "now", "r9", "r9w"]]
    d = pd.read_parquet(r8 / "old_day.parquet")
    d["date"] = pd.to_datetime(d.date)
    t = q[q.target.isin(O.DAY.values())].assign(target=lambda x: x.target.map({v: k for k, v in O.DAY.items()})).rename(columns={"key": "item", "r9": "c9", "r9w": "c9w", "now": "now9"})
    d = d.merge(t, on=["item", "date", "target"], how="left")
    d["r9"], d["r9w"] = d.now + d.c9, d.now + d.c9w
    d["name"], d["view"], d["block"] = d.target.map(S.DAY_NAME), "all", d.block.astype(str)
    m = pd.read_parquet(r8 / "old_mon.parquet")
    tr = add_t9(pd.read_parquet(r8 / "trans8.parquet"))
    tr["t8"] = tr.t9  # 전환 줄은 9차 값(t8과 평년의 평균)을 쓴다
    for c in ("r9", "r9w"):
        got = O.month_pred(m[["item", "month", "on", "origin", "k", "goal"]], q.assign(g8=q[c]), tr)
        m[c] = got.g8.to_numpy()
        m["src9"] = got.src.to_numpy()
    m["name"], m["now"] = m.k.map(S.MON_NAME), np.nan
    m = m.reset_index(drop=True)
    eom = m.on == m.groupby(["item", "month"]).on.transform("max")
    frames = {"all": m, "eom": m[eom], **{f"d{x}": m[m.on == x] for x in DAYS}}
    rows, meth, kept = [], [], []

    def cell(g, item, name, view):
        g = g[(g.period == side)].dropna(subset=["actual", "prior"]).copy()
        if g.block.nunique() < 8:
            return
        has = g.r9.notna()
        g["y"] = g.actual
        g["r9"], g["r9w"] = g.r9.fillna(g.prior), g.r9w.fillna(g.prior)
        g["r9b"], g["r9wb"] = np.where(has, (g.r9 + g.prior) / 2, g.prior), np.where(has, (g.r9w + g.prior) / 2, g.prior)
        base = [c for c in ("prior", "g8", "g8b", "base", "r7_served") if c in g and g[c].notna().all()]
        mc = {b: ape(g[b], g.y).mean() for b in base}
        best = min(mc, key=mc.get)
        g["now_level"] = 0.0
        if view == "all":
            kept.append(g.assign(target=name).reindex(columns=["item", "target", "date", "origin", "on", "block", "actual", "prior", "g8b", "r9", "r9b", "r9w"]))
        meth.extend({"item": item, "target": name, "view": view, "method": c, "mape": ape(g[c], g.y).mean(), "n": len(g)} for c in [*base, "r9", "r9b", "r9w", "r9wb"])
        for cand in ("r9", "r9b", "r9w", "r9wb"):
            rows.append({"item": item, "target": name, "view": view, "cand": cand, "best": best, "prior_mape": mc["prior"], "covered_pct": has.mean() * 100, **judge(g, cand, best)})

    for (item, name), g in d.groupby(["item", "name"], sort=False):
        cell(g, item, name, "all")
    for view, f in frames.items():
        for (item, name), g in f.groupby(["item", "name"], sort=False):
            if view in ("all", "eom", "d23") or name == "NM":
                cell(g, item, name, view)
    return pd.DataFrame(rows), pd.DataFrame(meth), pd.concat(kept, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    ap.add_argument("--experts", default="experts9.parquet")
    a = ap.parse_args()
    e = pd.read_parquet(a.work / a.experts)
    if a.period == "dev":
        e = e[e.date < "2022-01-01"]
    e = combine(e)
    if a.period == "head":
        e.to_parquet(a.work / "pred9.parquet")
    p8 = pd.read_parquet(a.r8 / "pred8.parquet", columns=["key", "date", "target", *R8])
    mid = p8[p8.target.isin(["m1", "m3"])].groupby(["key", "date"])[R8].agg(["mean", "size"])  # 8차에는 두 달 뒤가 없어 다음 달과 석 달 뒤의 평균을 8차 값으로 둔다(독립 감사 뒤 더함)
    mid = pd.DataFrame({c: mid[(c, "mean")].where(mid[(c, "size")] == 2) for c in R8}).reset_index().assign(target="m2")
    p8 = pd.concat([p8, mid[mid.g8.notna()]], ignore_index=True)
    r, meth, abl = pool(e, p8, a.period)
    o, om, kept = old_items(e, a.r8, a.period)
    if a.period == "head" and len(o):
        kept["date"] = pd.to_datetime(kept.date).fillna(pd.to_datetime(kept.origin.astype(str), errors="coerce"))
        kept.drop(columns="origin").to_parquet(a.work / "old9_pred.parquet")
        k = o["item"] + "|" + o.target + "|" + o["view"] + "|" + o.cand
        main = ((o["view"] == "all") & o.target.isin(["D7", "D30", "M3", "M6"])) | ((o["view"] == "d23") & (o.target == "NM"))
        o["holm_p"] = k.map(S.holm(dict(zip(k[main], o.p[main]))))
    for name, t in (("pool", r), ("pool_methods", meth), ("ablation", abl), ("old", o), ("old_methods", om)):
        t.round(4).to_csv(a.work / f"{a.period}_{name}.csv", index=False)
    if a.period == "dev":  # 기존 품목의 주 후보를 개발 기간에서 정해 둔다(대표 기간을 채점하기 전에 커밋)
        q = o[(o["view"] == "all") & o.cand.isin(["r9", "r9b"]) & (o.covered_pct > 50)].pivot_table(index=["item", "target"], columns="cand", values="r9_mape")
        q["choice"] = np.where(q.r9 < q.r9b, "r9", "r9b")
        q.reset_index().round(3).to_csv(a.work / "choice9.csv", index=False)
    print(len(r), len(o), len(abl))
