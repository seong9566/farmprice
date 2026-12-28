"""7차 채점: 모든 방법을 같은 줄에서 견주고, 주 후보 r7_stack을 계획서(5절 H1, 덧붙임 1)의 규칙으로 판정한다.

    python scripts/research/r7/score7.py --out out/r7      # scores.csv, verdicts.csv, targets.csv, by_year.csv, by_day.csv, annual.csv

구간과 검정은 정답의 달(목표 달)로 묶는다. 같은 달을 여러 날 예측한 줄은 한 표본이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X

TARGET = {  # 지시문 2절의 목표 MAPE(%)
    "onion": {"D7": 3.5, "D30": 8.0, "NM": 6.5, "M3": 13, "M6": 15, "ANN": 18}, "bulb": {"NM": 3.5, "M3": 4.5, "M6": 6, "ANN": 9},
    "clove": {"D7": 0.5, "D30": 2.0, "NM": 1.8, "M3": 4, "M6": 5, "ANN": 7}, "apple": {"D7": 2.5, "D30": 6.5, "NM": 6.0, "M3": 11, "M6": 14, "ANN": 13},
    "pear": {"D7": 2.5, "D30": 7.0, "NM": 6.0, "M3": 11, "M6": 14, "ANN": 11}, "beef": {"D7": 1.5, "D30": 2.5, "NM": 2.5, "M3": 4, "M6": 6, "ANN": 5.5},
    "pork": {"D7": 2.0, "D30": 4.0, "NM": 3.5, "M3": 4.5, "M6": 5.5, "ANN": 6},
}
DAY_NAME = {"d7": "D7", "d30": "D30", "avg7": "A7", "avg30": "A30"}
MON_NAME = {1: "NM", 2: "M3c", 3: "M3", 5: "M6c", 6: "M6"}
PRIMARY = ("D7", "D30", "NM", "M3", "M6")
DAY_SIMPLE, DAY_PRIOR = ["now", "ma7", "ma30", "season_half"], ["r4_stack", "r2_ridge_heads", "r3_ridge_heads"]
DAY_OTHER = ["ridge", "lgbm", "fm", "r7_stack_nofm"]
MON_SIMPLE, MON_PRIOR = ["S_last", "mtd_05", "ma7", "ma30", "season_half"], ["r4_stack", "r6_adapt_smooth", "r6_fixed_share", "r6_stacking", "r2_ridge_heads"]
MON_OTHER = ["ridge_e", "lgbm_e", "fm", "r7_stack_nofm"]
OTHER = ("2017-01", "2021-12")
DRAWS = 2000


def block_ci(block: np.ndarray, gain: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """목표 달 블록을 다시 뽑은 평균 차이의 90% 구간."""
    s = pd.DataFrame({"b": block, "g": gain}).groupby("b").g.agg(["sum", "size"])
    if len(s) < 6:
        return np.nan, np.nan
    pick = np.random.default_rng(seed).integers(0, len(s), (DRAWS, len(s)))
    m = s["sum"].to_numpy()[pick].sum(axis=1) / s["size"].to_numpy()[pick].sum(axis=1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def block_p(block: np.ndarray, gain: np.ndarray, lag: int = 1) -> float:
    """달 평균 차이가 0인지의 양쪽 검정(시차 1의 Newey-West 분산)."""
    from scipy.stats import t as tdist

    m = pd.Series(gain).groupby(block).mean().sort_index().to_numpy()
    n = len(m)
    if n < 6:
        return np.nan
    e = m - m.mean()
    var = (e @ e) / n + sum(2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
    if var <= 0:
        return np.nan
    return float(2 * tdist.sf(abs(m.mean()) / np.sqrt(var / n), n - 1))


def holm(p: dict) -> dict:
    keys = sorted((k for k in p if np.isfinite(p[k])), key=p.get)
    out, top = {}, 0.0
    for i, k in enumerate(keys):
        top = max(top, min(1.0, (len(keys) - i) * p[k]))
        out[k] = top
    return out


def period_of(item: str, block: pd.Series) -> pd.Series:
    """정답의 달로 나눈 구간 이름."""
    return pd.Series(np.select([(block >= X.head_from(item)) & (block <= X.HEAD_TO), (block >= OTHER[0]) & (block <= OTHER[1])], ["head", "other"], ""), block.index)


def mape(q: pd.DataFrame, c: str) -> float:
    return float(X.ape(q[c], q.actual).mean()) if len(q) else np.nan


def score_rows(q: pd.DataFrame, methods: list[str], **tags) -> list[dict]:
    rows = []
    for c in methods:
        if c in q and q[c].notna().any():
            u = q[q[c].notna()]
            e = X.ape(u[c], u.actual)
            rows.append({**tags, "method": c, "mape": e.mean(), "median_ape": np.median(e), "top10_mape": np.sort(e)[-max(1, len(e) // 10):].mean(),
                         "bias_pct": (np.exp(u[c] - u.actual) - 1).mean() * 100, "n": len(u), "blocks": u.block.nunique()})
    return rows


def verdict(q: pd.DataFrame, base: str, rivals: list[str], item: str, name: str, view: str, primary: bool) -> dict:
    """대표 기간 공통 표본에서 r7_stack을 운영(base)과 가장 좋은 경쟁 후보에 견준다."""
    rivals = [c for c in rivals if c in q and q.loc[q.period == "head", c].notna().mean() > 0.5]  # 대표 기간의 절반 넘게 값이 있는 후보만
    c = q.dropna(subset=["r7_stack", base, *rivals])
    head, other = c[c.period == "head"], c[c.period == "other"]
    if head.block.nunique() < 12:
        return {}
    scores = {r: mape(head, r) for r in rivals}
    best = min(scores, key=scores.get)
    e7, eb, er = (X.ape(head[k], head.actual) for k in ("r7_stack", base, best))
    low_b, high_b = block_ci(head.block.to_numpy(), e7 - eb)
    low_r, high_r = block_ci(head.block.to_numpy(), e7 - er)
    rel_base, rel_best = 1 - e7.mean() / eb.mean(), 1 - e7.mean() / er.mean()
    year = head.block.str[:4]
    better = (pd.Series(e7 - er, head.index).groupby(year).mean() < 0)
    if abs(rel_best) <= 0.01:
        decision = "TIE"
    elif rel_best > 0 and high_r < 0 and rel_base >= 0.05:
        decision = "CONFIRMED"
    elif rel_best > 0:
        decision = "BETTER_NOT_SIG"
    else:
        decision = "WORSE"
    return {"item": item, "target": name, "view": view, "primary": primary, "n": len(head), "blocks": head.block.nunique(), "base": base, "base_mape": eb.mean(), "r7_mape": e7.mean(),
            "gain_vs_base_pct": rel_base * 100, "base_ci_low": low_b, "base_ci_high": high_b, "p_vs_base": block_p(head.block.to_numpy(), e7 - eb),
            "best_rival": best, "rival_mape": er.mean(), "gain_vs_rival_pct": rel_best * 100, "rival_ci_low": low_r, "rival_ci_high": high_r,
            "p_vs_rival": block_p(head.block.to_numpy(), e7 - er), "better_years": int(better.sum()), "years": int(len(better)),
            "other_base": mape(other, base), "other_r7": mape(other, "r7_stack"), "other_rival": mape(other, best), "other_blocks": other.block.nunique(), "decision": decision}


def load_day(out: Path) -> pd.DataFrame:
    d = pd.read_parquet(out / "day7_pred.parquet")
    d = d[d.actual.notna()].copy()
    span = d.target.str.lstrip("davg").astype(int)
    d["block"] = (d.date + pd.to_timedelta(span, unit="D")).dt.to_period("M").astype(str)
    d["period"] = pd.concat([period_of(i, g.block) for i, g in d.groupby("item")]).reindex(d.index)
    d.loc[~d.same.astype(bool), "period"] = d.period.where(d.same.astype(bool), d.period.replace({"head": "", "other": "other_B"}))
    return d


def load_mon(out: Path, data_dir: Path | None = None) -> pd.DataFrame:
    m = pd.read_parquet(out / "mon7_pred.parquet")
    m = m[m.actual.notna()].copy()
    m["block"] = m.goal
    m["period"] = pd.concat([period_of(i, g.block) for i, g in m.groupby("item")]).reindex(m.index)
    live_b = m["item"].isin(X.LIVE) & (m.definition == "B")
    m.loc[live_b, "period"] = m.period[live_b].replace({"other": "other_B", "head": ""})
    m.loc[(m["item"] == "beef") & (m.goal < "2023-04") & (m.period == "other"), "period"] = "other_B"
    last = pd.PeriodIndex(m.month, freq="M").days_in_month
    m["eom"] = m.on.to_numpy() == np.asarray(last)
    if data_dir is not None and (f := data_dir / "processed/research-r2/livestock_formal.parquet").exists():  # 2차 한우 릿지의 다음 달 값
        p = pd.read_parquet(f)
        p = p[(p["item"] == "beef") & (p.target == "next_month")].set_index("date").ridge_heads
        at = (m["item"] == "beef") & (m.k == 1)
        m.loc[at, "r2_ridge_heads"] = p.reindex(pd.to_datetime(m.date[at])).to_numpy()
    return m


def run(out: Path, data_dir: Path | None) -> dict[str, pd.DataFrame]:
    d, m = load_day(out), load_mon(out, data_dir)
    scores, verdicts, years, days = [], [], [], []
    for (item, target), g in d.groupby(["item", "target"], sort=False):
        name = DAY_NAME[target]
        methods = [*DAY_SIMPLE, *DAY_PRIOR, *DAY_OTHER, "r7_stack"]
        for period, q in g.groupby("period"):
            if period:
                scores += score_rows(q, methods, item=item, target=name, view="all", sample="each", period=period)
                scores += score_rows(q.dropna(subset=["r7_stack"]), methods, item=item, target=name, view="all", sample="common", period=period)
        v = verdict(g, "now", [c for c in DAY_SIMPLE + DAY_PRIOR if c != "now"] + ["now"], item, name, "all", name in PRIMARY)
        if v:
            verdicts.append(v)
        q = g[g.period.isin(["head", "other", "other_B"])].dropna(subset=["r7_stack"])
        years += score_rows_by(q, ["now", "r7_stack", *DAY_PRIOR], q.block.str[:4], "year", item=item, target=name)
    for (item, k), g in m.groupby(["item", "k"], sort=False):
        name = MON_NAME[k]
        methods = ["base", *MON_SIMPLE, *MON_PRIOR, *MON_OTHER, "r7_stack", "r7_served"]
        views = {"all": g, "d23": g[g.on == 23], "eom": g[g.eom]} if item != "bulb" else {"all": g}
        for view, part in views.items():
            for period, q in part.groupby("period"):
                if not period:
                    continue
                scores += score_rows(q, methods, item=item, target=name, view=view, sample="served", period=period)
                c = q[q.comparable.astype(bool)].dropna(subset=["r7_stack"]) if item != "bulb" else q
                scores += score_rows(c, methods, item=item, target=name, view=view, sample="common", period=period)
            if item != "bulb":
                v = verdict(part[part.comparable.astype(bool)], "base", [*MON_SIMPLE, *MON_PRIOR, "base"], item, name, view, name in PRIMARY and view == "all")
                if v:
                    verdicts.append(v)
        q = g[g.period.isin(["head", "other", "other_B"])]
        years += score_rows_by(q, ["base", "S_last", "r7_served", "r4_stack", "r6_adapt_smooth"], q.block.str[:4], "year", item=item, target=name)
        if k == 1:
            days += score_rows_by(q[q.period == "head"], ["base", "S_last", "mtd_05", "ma7", "r7_served", "r4_stack", "r6_adapt_smooth", "r6_fixed_share", "r6_stacking"], q[q.period == "head"].on, "on", item=item, target=name)
    v = pd.DataFrame(verdicts)
    key = v["item"] + "|" + v.target + "|" + v["view"]
    h = holm(dict(zip(key[v.primary], v.p_vs_base[v.primary])))
    v["holm_p_vs_base"] = key.map(h)
    hr = holm(dict(zip(key[v.primary], v.p_vs_rival[v.primary])))
    v["holm_p_vs_rival"] = key.map(hr)
    a = pd.read_parquet(out / "ann7.parquet")
    a = a[a.actual.notna()].assign(block=lambda t: t.month, year=lambda t: t.month.str[:4].astype(int))
    ann = []
    for item, g in a.groupby("item", sort=False):
        for label, q in (("2017-2026", g), ("2022-2026", g[g.year >= 2022]), ("2017-2021", g[g.year <= 2021])):
            ann += score_rows(q, ["oper", "last", "normal", "last_year"], item=item, target="ANN", period=label)
    return {"scores": pd.DataFrame(scores), "verdicts": v, "by_year": pd.DataFrame(years), "by_day": pd.DataFrame(days), "annual": pd.DataFrame(ann)}


def score_rows_by(q: pd.DataFrame, methods: list[str], by: pd.Series, label: str, **tags) -> list[dict]:
    rows = []
    for key, part in q.groupby(by.to_numpy()):
        r = {**tags, label: key, "n": len(part), "blocks": part.block.nunique()}
        for c in methods:
            if c in part and part[c].notna().any():
                r[c] = mape(part[part[c].notna()], c)
        rows.append(r)
    return rows


def targets(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """지시문 2절의 표: 품목 × 기간마다 목표, 운영(현재 가격), 1~6차 최고, 7차, 달성 여부. 대표 기간·서비스 표본."""
    s, rows = t["scores"], []
    s = s[s.period == "head"]
    pick = lambda item, name, view, sample, method: s[(s["item"] == item) & (s.target == name) & (s["view"] == view) & (s["sample"] == sample) & (s.method == method)].mape  # noqa: E731
    for item, goals in TARGET.items():
        for name, goal in goals.items():
            if name == "ANN":
                a = t["annual"]
                v = a[(a["item"] == item) & (a.period == "2017-2026") & (a.method == "oper")].mape
                rows.append({"item": item, "target": name, "view": "12월 초", "goal": goal, "oper": v.iloc[0], "r7": v.iloc[0], "r7_method": "운영(새 후보 없음)"})
                continue
            day = name in ("D7", "D30")
            for view in (("all",) if day else ("d23", "all", "eom") if name == "NM" else ("all", "d23")):
                if item == "bulb" and view != "all":
                    continue
                base = pick(item, name, view, "each" if day else "served", "now" if day else "base")
                mine = pick(item, name, view, "each" if day else "served", "r7_stack" if day else "r7_served")
                if base.empty or mine.empty:
                    continue
                r = {"item": item, "target": name, "view": view, "goal": goal, "oper": base.iloc[0], "r7": mine.iloc[0], "r7_method": "r7_stack"}
                c = s[(s["item"] == item) & (s.target == name) & (s["view"] == view) & (s["sample"] == "common")]
                prior = c[c.method.isin(DAY_PRIOR + MON_PRIOR) & (c.n >= 0.5 * c.n.max())]
                if len(prior):
                    b = prior.loc[prior.mape.idxmin()]
                    r |= {"prior": b.mape, "prior_method": b.method, "r7_common": c[c.method == "r7_stack"].mape.iloc[0] if (c.method == "r7_stack").any() else np.nan}
                rows.append(r)
    out = pd.DataFrame(rows)
    out["met"] = out.r7 <= out.goal
    out["gap_pp"] = out.r7 - out.goal
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    t = run(args.out, args.data_dir)
    t["targets"] = targets(t)
    for name, table in t.items():
        table.round(4).to_csv(args.out / f"{name}.csv", index=False)
    pd.set_option("display.width", 280, "display.max_columns", 40, "display.max_rows", 400)
    print(t["targets"].round(2).to_string())
    v = t["verdicts"]
    print(v[v.primary][["item", "target", "blocks", "base_mape", "r7_mape", "gain_vs_base_pct", "best_rival", "rival_mape", "gain_vs_rival_pct", "rival_ci_low", "rival_ci_high",
                        "better_years", "years", "other_base", "other_r7", "other_rival", "holm_p_vs_base", "decision"]].round(2).to_string())


if __name__ == "__main__":
    main()
