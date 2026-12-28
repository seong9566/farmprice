"""8차 채점(풀 전체): 줄 × 대상마다 단순 기준과 전역 모델을 같은 줄에서 견주고 계획서 5절의 규칙으로 판정한다.

    python scripts/research/r8/score8.py --out out/r8
    → pool_scores.csv, pool_verdicts.csv, pool_by_year.csv, ablation.csv, spike_prob.csv, spike_error.csv, direction.csv, coverage.csv, calibration.csv

pred8의 값은 모두 now 대비 로그 변화다. 구간과 검정은 정답의 달(목표 달)로 묶는다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "r7"))
from score7 import block_ci, block_p, holm  # noqa: E402

SIMPLE = ["now", "ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
MODELS = ["lgbm", "ridge", "g8", "g8s"]
SPAN = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "a7": 7, "a30": 30}
MON = {"m0": 0, "m1": 1, "m3": 3, "m6": 6}
NAME = {"d1": "D1", "d3": "D3", "d7": "D7", "d14": "D14", "d30": "D30", "a7": "A7", "a30": "A30", "m0": "CM", "m1": "NM", "m3": "M3", "m6": "M6"}
NEED = {"d7": 10, "d30": 15, "m1": 15, "m3": 10, "m6": 10}  # 지시문 6절: 단순 기준 대비 상대 감소 목표(%)
HEAD, OTHER = ("2022-01", "2026-11"), ("2017-01", "2021-12")
DAYS = (10, 15, 20, 23, 25)


def ape(pred, actual) -> np.ndarray:
    return np.abs(np.exp(np.asarray(pred, float) - np.asarray(actual, float)) - 1) * 100


def load(out: Path) -> pd.DataFrame:
    p = pd.read_parquet(out / "pred8.parquet")
    p = p[p.y.notna()].copy()
    p["now"] = 0.0  # 현재 가격 그대로 = 변화 0
    day = p.target.map(SPAN)
    mon = p.target.map(MON)
    block = np.where(day.notna(), (p.date + pd.to_timedelta(day.fillna(0), unit="D")).dt.to_period("M").astype(str),
                     (p.date.dt.to_period("M") + 0).astype(str))
    p["block"] = block
    m = mon.notna()
    p.loc[m, "block"] = [str(a + int(k)) for a, k in zip(p.date[m].dt.to_period("M"), mon[m])]
    p["period"] = np.select([(p.block >= HEAD[0]) & (p.block <= HEAD[1]), (p.block >= OTHER[0]) & (p.block <= OTHER[1])], ["head", "other"], "")
    return p[p.period != ""]


def views(g: pd.DataFrame, target: str) -> dict[str, pd.DataFrame]:
    """다음 달 예측의 기준일 보기. 10~25일은 그날 이전 나흘 안의 마지막 조사일."""
    if target != "m1":
        return {"all": g}
    month = g.date.dt.to_period("M")
    out = {"all": g, "first": g[g.date == g.groupby(month).date.transform("min")], "eom": g[g.date == g.groupby(month).date.transform("max")]}
    for d in DAYS:
        c = g[(g.date.dt.day <= d) & (g.date.dt.day >= d - 4)]
        out[f"d{d}"] = c[c.date == c.groupby(c.date.dt.to_period("M")).date.transform("max")]
    return out


def rows_of(q: pd.DataFrame, methods: list[str], **tags) -> list[dict]:
    out = []
    for c in methods:
        if c in q and q[c].notna().any():
            u = q[q[c].notna()]
            e = ape(u[c], u.y)
            out.append({**tags, "method": c, "mape": e.mean(), "median_ape": np.median(e), "top10_mape": np.sort(e)[-max(1, len(e) // 10):].mean(),
                        "bias_pct": np.expm1(u[c] - u.y).mean() * 100, "n": len(u), "blocks": u.block.nunique()})
    return out


def verdict(g: pd.DataFrame, cand: str, key: str, target: str, view: str) -> dict:
    head = g[g.period == "head"]
    simple = [c for c in SIMPLE if head[c].notna().mean() > 0.5]
    c = g.dropna(subset=[cand, *simple])
    head, other = c[c.period == "head"], c[c.period == "other"]
    if head.block.nunique() < 8 or len(head) < 30:
        return {}
    sc = {s: ape(head[s], head.y).mean() for s in simple}
    best = min(sc, key=sc.get)
    e, eb, en = ape(head[cand], head.y), ape(head[best], head.y), ape(head.now, head.y)
    lo, hi = block_ci(head.block.to_numpy(), e - eb)
    rel = 1 - e.mean() / eb.mean()
    year = head.block.str[:4]
    won = pd.Series(e - eb, head.index).groupby(year).mean() < 0
    need = NEED.get(target)
    if np.isfinite(hi) and hi < 0 and need and rel * 100 >= need:
        d = "MET"
    elif np.isfinite(hi) and hi < 0 and rel > 0:
        d = "IMPROVED"
    elif rel > 0.01:
        d = "BETTER_NOT_SIG"
    elif rel >= -0.01:
        d = "TIE"
    else:
        d = "WORSE"
    eo = ape(other[cand], other.y).mean() if len(other) else np.nan
    bo = ape(other[best], other.y).mean() if len(other) else np.nan
    top = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()  # noqa: E731
    return {"key": key, "target": NAME[target], "view": view, "cand": cand, "n": len(head), "blocks": head.block.nunique(), "now_mape": en.mean(), "best_simple": best, "simple_mape": eb.mean(),
            "cand_mape": e.mean(), "rel_gain_pct": rel * 100, "ci_low": lo, "ci_high": hi, "p": block_p(head.block.to_numpy(), e - eb), "years_won": int(won.sum()), "years": len(won),
            "top10_simple": top(eb), "top10_cand": top(e), "other_simple": bo, "other_cand": eo, "other_rel_gain_pct": (1 - eo / bo) * 100 if bo else np.nan, "need_pct": need, "decision": d}


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def run(out: Path) -> dict[str, pd.DataFrame]:
    p = load(out)
    scores, verdicts, years, abl, sp, se, dr, cov = [], [], [], [], [], [], [], []
    for (key, t), g in p.groupby(["key", "target"], sort=False):
        kind = g.kind.iat[0]
        for view, part in views(g, t).items():
            for period, q in part.groupby("period"):
                scores += rows_of(q.dropna(subset=["g8"]), SIMPLE + MODELS, key=key, kind=kind, target=NAME[t], view=view, period=period)
            for cand in ("g8",):
                v = verdict(part, cand, key, t, view)
                if v:
                    verdicts.append({**v, "kind": kind})
        c = g.dropna(subset=["g8"])
        for y, q in c.groupby(c.block.str[:4]):
            years.append({"key": key, "target": NAME[t], "year": y, "n": len(q), **{m: ape(q[m], q.y).mean() for m in ("now", "ma7", "season_half", "normal", "g8")}})
        head = c[c.period == "head"]
        if len(head) < 30:
            continue
        # 범위 포함률
        if head.q10.notna().sum() > 30:
            u = head.dropna(subset=["q10"])
            cov.append({"key": key, "target": NAME[t], "n": len(u), "cov50": ((u.y >= u.q25) & (u.y <= u.q75)).mean() * 100, "cov80": ((u.y >= u.q10) & (u.y <= u.q90)).mean() * 100,
                        "cov90": ((u.y >= u.q05) & (u.y <= u.q95)).mean() * 100, "width80_pct": np.expm1(u.q90 - u.q10).mean() * 100})
        if "p_up" not in head or head.p_up.notna().sum() < 30:
            continue
        u = head.dropna(subset=["p_up"])
        for g_ in ("cross", "weather", "grade", "festival", "heads"):
            d = ape(u.lgbm, u.y) - ape(u[f"lgbm_no_{g_}"], u.y)
            lo, hi = block_ci(u.block.to_numpy(), d)
            abl.append({"key": key, "kind": kind, "cat": u["cat"].iat[0], "target": NAME[t], "group": g_, "with": ape(u.lgbm, u.y).mean(), "without": ape(u[f"lgbm_no_{g_}"], u.y).mean(),
                        "diff_pp": d.mean(), "ci_low": lo, "ci_high": hi, "p": block_p(u.block.to_numpy(), d)})
        for side in ("up", "dn"):
            y, pr = u[f"spike_{side}"].to_numpy(), u[f"p_{side}"].to_numpy()
            base = y.mean()
            sp.append({"key": key, "target": NAME[t], "side": side, "rate": base * 100, "auc": auc(y, pr), "brier": ((pr - y) ** 2).mean(), "brier_base": base * (1 - base),
                       "skill": 1 - ((pr - y) ** 2).mean() / (base * (1 - base)) if 0 < base < 1 else np.nan, "n": len(u), "events_blocks": u.block[y == 1].nunique()})
            seg = u[y == 1]
            if seg.block.nunique() >= 6:
                simple = [s for s in SIMPLE if seg[s].notna().all()]
                best = min(simple, key=lambda s: ape(u[s], u.y).mean())
                r = {"key": key, "target": NAME[t], "side": side, "blocks": seg.block.nunique(), "n": len(seg), "best_simple": best}
                for m in (best, "g8", "g8s"):
                    r["simple" if m == best else m] = ape(seg[m], seg.y).mean()
                for m in ("g8", "g8s"):
                    lo, hi = block_ci(seg.block.to_numpy(), ape(seg[m], seg.y) - ape(seg[best], seg.y))
                    r[f"{m}_ci_low"], r[f"{m}_ci_high"] = lo, hi
                se.append(r)
        # 방향: 가장 확률 높은 쪽을 고름. 계절 규칙은 season_full 의 부호
        flat = 0.01 if key == "clove" else 0.02
        cls = np.where(u.dir_up == 1, 1, np.where(u.dir_dn == 1, -1, 0))
        pf = (1 - u.pd_up - u.pd_dn).clip(lower=0)
        pick = np.select([(u.pd_up >= u.pd_dn) & (u.pd_up >= pf), (u.pd_dn > u.pd_up) & (u.pd_dn >= pf)], [1, -1], 0)
        sea = np.where(u.season_full > np.log1p(flat), 1, np.where(u.season_full < np.log1p(-flat), -1, 0))
        share = pd.Series(cls).value_counts(normalize=True)
        b3 = sum(((u[c] if c != "f" else pf) - (cls == k)) ** 2 for c, k in (("pd_up", 1), ("pd_dn", -1), ("f", 0))).mean()
        b3_base = sum((share.get(k, 0) - (cls == k)) ** 2 for k in (1, -1, 0)).mean()
        dr.append({"key": key, "target": NAME[t], "n": len(u), "hit": (pick == cls).mean() * 100, "hit_season_rule": (sea == cls).mean() * 100, "hit_base_rate": share.max() * 100,
                   "brier3": b3, "brier3_base": b3_base, "skill": 1 - b3 / b3_base})
    v = pd.DataFrame(verdicts)
    main = (v["view"] == "all") & v.target.isin(["D7", "D30", "NM", "M3", "M6"])
    k = v.key + "|" + v.target + "|" + v["view"]
    v["holm_p"] = k.map(holm(dict(zip(k[main], v.p[main]))))
    a = pd.DataFrame(abl)
    if len(a):
        ka = a.key + "|" + a.target + "|" + a.group
        a["holm_p"] = ka.map(holm(dict(zip(ka, a.p))))
    # 확률 믿음 곡선(전체 묶음)
    h = p[(p.period == "head") & p.p_up.notna()] if "p_up" in p else p.iloc[:0]
    cal = []
    for t, g in h.groupby("target"):
        for side in ("up", "dn"):
            b = pd.cut(g[f"p_{side}"], [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
            for name, q in g.groupby(b, observed=True):
                cal.append({"target": NAME[t], "side": side, "bin": str(name), "n": len(q), "mean_prob": q[f"p_{side}"].mean() * 100, "observed": q[f"spike_{side}"].mean() * 100})
    return {"pool_scores": pd.DataFrame(scores), "pool_verdicts": v, "pool_by_year": pd.DataFrame(years), "ablation": a, "spike_prob": pd.DataFrame(sp), "spike_error": pd.DataFrame(se),
            "direction": pd.DataFrame(dr), "coverage": pd.DataFrame(cov), "calibration": pd.DataFrame(cal)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = run(a.out)
    for name, table in t.items():
        table.round(4).to_csv(a.out / f"{name}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    v = t["pool_verdicts"]
    print(v[(v["view"] == "all") & v.target.isin(["D7", "D30", "NM", "M3", "M6"])][["key", "kind", "target", "blocks", "now_mape", "best_simple", "simple_mape", "cand_mape", "rel_gain_pct", "ci_high", "years_won", "years", "other_rel_gain_pct", "holm_p", "decision"]].round(2).to_string())
