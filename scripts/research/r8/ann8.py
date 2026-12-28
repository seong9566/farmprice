"""8차 H5: 12월 초에 예측하는 이듬해 1~12월 월평균(연간 고정 예측).

    python scripts/research/r8/ann8.py --out out/r8 --data-dir data      # ann8.parquet, ann_scores.csv

a8 = 평년 계절 수준(지난 다섯 해 같은 달 평균) + 풀 전체에서 배운 되돌림(최근 12달과 마지막 달의 평년 대비 편차, 부류별 기울기).
해마다 12월 1일에 그때까지 정답이 나온 줄만으로 다시 배운다. 기존 일곱 품목은 화면의 공식 월 가격과 7차 표(ann7)의 운영 예측을 쓴다.
a8b = a8과 운영 예측의 단순 평균. 값은 로그 가격.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent.parent / "r7"))
OLD = ("onion", "bulb", "clove", "apple", "pear", "beef", "pork")
OLD_CAT = {"onion": "spice", "bulb": "spice", "clove": "spice", "apple": "fruit", "pear": "fruit", "beef": "live", "pork": "live"}


def monthly_pool(out: Path, data_dir: Path) -> tuple[dict[str, pd.Series], dict[str, str]]:
    import data7 as X

    s, meta = pd.read_parquet(out / "series8.parquet"), pd.read_csv(out / "series_meta.csv").set_index("key")
    pool, cat = {}, {}
    for key, g in s.groupby("key"):
        if key in OLD or key in ("apple_rep", "pear_rep", "bulb_daeseo", "bulb_nanji"):
            continue
        lv = np.exp(g.set_index("date").x)
        grp = lv.groupby(lv.index.to_period("M"))
        pool[key], cat[key] = np.log(grp.mean())[grp.size() >= 5], meta.cat[key]
    for key, m in X.official(data_dir).items():
        pool[key], cat[key] = m.dropna(), OLD_CAT[key]
    return pool, cat


def normal(m: pd.Series, month: pd.Period, before: pd.Period) -> float:
    """before 이전에 끝난 달들 가운데 같은 달 최근 다섯 해 평균(두 해 이상)."""
    v = [m.get(month - 12 * j, np.nan) for j in range(1, 8) if month - 12 * j < before]
    v = [x for x in v if np.isfinite(x)][:5]
    return float(np.mean(v)) if len(v) >= 2 else np.nan


def rows(pool: dict[str, pd.Series], cat: dict[str, str]) -> pd.DataFrame:
    out = []
    for key, m in pool.items():
        for y in range(2012, 2027):
            cut = pd.Period(f"{y}-12", "M")  # 12월 초: 11월까지 공개
            recent = [(p, m.get(p, np.nan) - normal(m, p, p)) for p in pd.period_range(cut - 12, cut - 1, freq="M")]
            dev = [d for _, d in recent if np.isfinite(d)]
            if not dev:
                continue
            last_val = next((m[p] for p in reversed(pd.period_range(cut - 12, cut - 1, freq="M")) if p in m.index), np.nan)
            for h in range(1, 13):
                goal = cut + h
                n = normal(m, goal, cut)
                if not np.isfinite(n):
                    continue
                out.append({"key": key, "cat": cat[key], "cut": str(cut - 1), "year": y + 1, "month": str(goal), "h": h + 1, "normal": n, "dev12": float(np.mean(dev)), "devlast": dev[-1],
                            "last": last_val, "last_year": m.get(goal - 12, np.nan), "actual": m.get(goal, np.nan)})
    return pd.DataFrame(out)


def fit(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["a8"] = np.nan
    cats = sorted(t["cat"].unique())

    def x(d):
        dum = np.column_stack([(d["cat"] == c).to_numpy().astype(float) for c in cats])
        return np.column_stack([d.dev12, d.devlast, dum, d.dev12.to_numpy()[:, None] * dum])

    goal = pd.PeriodIndex(t.month, freq="M")
    for y in sorted(t.year.unique()):
        cut = pd.Period(f"{y - 1}-12", "M")
        for half in (0, 1):
            part = (t.h <= 7) if half == 0 else (t.h > 7)
            tr = (goal < cut) & t.actual.notna() & part
            te = (t.year == y) & part
            if tr.sum() < 200 or te.sum() == 0:
                continue
            a = t[tr]
            r = (a.actual - a.normal)
            m = Ridge(alpha=5.0).fit(x(a), r.clip(*r.quantile([0.01, 0.99])))
            t.loc[te, "a8"] = t.normal[te] + m.predict(x(t[te]))
    return t


def score(t: pd.DataFrame, ann7: pd.DataFrame) -> pd.DataFrame:
    ape = lambda p, y: np.abs(np.exp(p - y) - 1) * 100  # noqa: E731
    o = ann7[["item", "month", "oper", "actual"]].rename(columns={"item": "key", "actual": "actual7"})
    t = t.merge(o, how="left", on=["key", "month"])
    t["actual"] = t.actual7.fillna(t.actual)
    t["a8b"] = (t.a8 + t.oper) / 2
    t = t[t.actual.notna() & t.a8.notna() & (t.year >= 2017)]
    out, rng = [], np.random.default_rng(0)
    for key, g in t.groupby("key"):
        for label, q in (("2017-2026", g), ("2022-2026", g[g.year >= 2022]), ("2017-2021", g[g.year <= 2021])):
            if q.year.nunique() < 3:
                continue
            r = {"key": key, "cat": g["cat"].iat[0], "period": label, "years": q.year.nunique(), "n": len(q)}
            for c in ("normal", "last", "last_year", "oper", "a8", "a8b"):
                u = q[q[c].notna()]
                r[c] = ape(u[c], u.actual).mean() if len(u) >= 0.8 * len(q) else np.nan
            rival = "oper" if np.isfinite(r["oper"]) else min(("normal", "last", "last_year"), key=lambda c: r[c] if np.isfinite(r[c]) else 1e9)
            cand = "a8"
            u = q.dropna(subset=[rival, cand])
            d = pd.Series(ape(u[cand], u.actual) - ape(u[rival], u.actual)).groupby(u.year.to_numpy()).agg(["sum", "size"])
            pick = rng.integers(0, len(d), (2000, len(d)))
            boot = d["sum"].to_numpy()[pick].sum(1) / d["size"].to_numpy()[pick].sum(1)
            r |= {"rival": rival, "rel_gain_pct": (1 - r[cand] / r[rival]) * 100, "ci_low": np.quantile(boot, 0.05), "ci_high": np.quantile(boot, 0.95),
                  "years_won": int((d["sum"] < 0).sum())}
            out.append(r)
    return pd.DataFrame(out), t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    a = ap.parse_args()
    pool, cat = monthly_pool(a.out, a.data_dir)
    t = fit(rows(pool, cat))
    s, t = score(t, pd.read_parquet(a.data_dir / "processed/research-r7/ann7.parquet"))
    t.to_parquet(a.out / "ann8.parquet")
    s.round(3).to_csv(a.out / "ann_scores.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 300)
    print(s[s.period == "2017-2026"].round(2).to_string())
