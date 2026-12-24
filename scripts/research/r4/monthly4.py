"""R4-PANEL, R4-FM, R4-STORE, R4-DEV, R4-ORACLE, R4-RISK: 일곱 가격의 월 예측(1~13개월 뒤, 12월 초 고정 포함).

    python scripts/research/r4/monthly4.py --data-dir data --out data/processed/research-r4   # 약 1분. base_monthly.py, fm.py 다음

기준은 운영 예측(base_monthly.parquet)이다. 배우는 방법은 모두 해마다 11월 가격까지 정답이 나온 과거 예측만 쓰고 이듬해 10월 예측까지 쓴다.
계획은 docs/research/round4/RESEARCH_PLAN_R4.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import judge4 as J  # noqa: E402
from base_monthly import SERIES, prices  # noqa: E402
from short_term import ridge_fit  # noqa: E402

KEY = ["series", "cut", "month", "h"]
MIN_ROWS = 60
RATE, SHRINK = 0.04, {"onion": 0.02, "bulb": 0.017, "clove": 0.017}  # 연 금리, 한 달 감모율(통마늘은 월보의 7월~2월 13%, 양파는 가정)
STORE_COST = 7.5  # 원/kg/월. storage_cost.csv의 빌린 창고 6.3~8.6의 가운데
OLD_LAST = {"onion": 3, "bulb": 5, "clove": 5}
TARGETS = ("A_level", "B_change", "C_vs_normal", "D_deseason", "E_oper_error")
LOSS = {"l2": {"objective": "l2"}, "l1": {"objective": "l1"}, "huber": {"objective": "huber", "alpha": 0.9}, "q50": {"objective": "quantile", "alpha": 0.5}}


def load(out: Path) -> pd.DataFrame:
    d = pd.read_parquet(out / "base_monthly.parquet")
    return d.assign(cut=pd.PeriodIndex(d.cut, freq="M"), month=pd.PeriodIndex(d.month, freq="M")).sort_values(KEY, ignore_index=True)


def fold(cut: pd.PeriodIndex) -> np.ndarray:
    """예측 묶음의 해. 11월 가격까지 안 예측(12월 초)부터 이듬해 10월 가격까지 안 예측이 한 묶음이다."""
    return np.where(cut.month >= 11, cut.year + 1, cut.year)


def folds(d: pd.DataFrame, first: int = 2013):
    """(해, 배울 줄, 예측할 줄). 배울 줄은 목표 달이 전년 11월까지인 것."""
    cut, month = pd.PeriodIndex(d.cut), pd.PeriodIndex(d.month)
    f = fold(cut)
    for year in range(first, f.max() + 1):
        end = pd.Period(year=year - 1, month=11, freq="M")
        yield year, np.asarray((month <= end) & d.actual.notna()), f == year


def features(d: pd.DataFrame, series: dict[str, pd.Series]) -> pd.DataFrame:
    at = lambda k: np.array([series[s].get(c - k, np.nan) for s, c in zip(d.series, d.cut)])  # noqa: E731
    x = pd.DataFrame({"now_vs_normal": d["last"] - d.normal_now, "goal_normal_vs_oper": d.normal - d.oper, "now_vs_oper": d["last"] - d.oper,
                      "supply_vs_oper": d.supply_only - d.oper, "last_year_vs_oper": d.last_year - d.oper, "chg1": d["last"] - at(1),
                      "chg3": d["last"] - at(3), "chg12": d["last"] - at(12), "h": d.h / 12}, index=d.index)
    x["normal_x_h"] = x.now_vs_normal * x.h
    x["season"] = d.normal - d.normal_now
    for s in SERIES[:-1]:
        x[f"is_{s}"] = (d.series == s).astype(float)
    return x


def scale(y: np.ndarray, series: pd.Series, know: np.ndarray) -> np.ndarray:
    sd = pd.Series(y[know]).groupby(series[know].to_numpy()).std()
    return series.map(sd).fillna(sd.mean()).to_numpy()


def learned(d: pd.DataFrame, x: pd.DataFrame, base: np.ndarray, how: str) -> np.ndarray:
    """actual − base를 품목마다 표준편차로 나눠 일곱 가격을 함께 배운 예측값(로그 차이)."""
    y, out = (d.actual - base).to_numpy(), np.full(len(d), np.nan)
    for _, know, test in folds(d):
        know = know & np.isfinite(y)
        if know.sum() < 200:
            continue
        sd = scale(y, d.series, know)
        if how == "ridge":
            z = ridge_fit(x[know].to_numpy(float), y[know] / sd[know])(x[test].to_numpy(float))
        else:
            weight = None
            params = {"num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 60, "feature_fraction": 0.7, "bagging_fraction": 0.7,
                      "bagging_freq": 1, "verbose": -1, "seed": 0, "num_threads": 4}
            if how == "weighted":  # 큰 오차에 무게를 더 준다(문턱은 배우는 자료의 상위 20%)
                size = np.abs(y[know] / sd[know])
                weight, params["objective"] = 1 + 2 * (size > np.quantile(size, 0.8)), "l1"
            else:
                params |= LOSS[how]
            z = lgb.train(params, lgb.Dataset(x[know], y[know] / sd[know], weight=weight), 200).predict(x[test])
        out[test] = z * sd[test]
    return out


def panel(d: pd.DataFrame, series: dict[str, pd.Series]) -> pd.DataFrame:
    x = features(d, series)
    base = {"A_level": 0 * d["last"], "B_change": d["last"], "C_vs_normal": d.normal, "D_deseason": d["last"] + (d.normal - d.normal_now), "E_oper_error": d.oper}
    level = x.assign(now=d["last"], normal=d.normal)  # 절대 가격을 배우려면 수준이 있어야 해 다섯 목표가 모두 같은 특징을 쓴다
    for name in TARGETS:
        b = base[name].to_numpy(float)
        d[f"ridge_{name}"] = b + learned(d, level, b, "ridge")
        d[f"lgbm_{name}"] = b + learned(d, level, b, "l1")
    e = learned(d, x, d.oper.to_numpy(), "ridge")
    d["resid_panel"], d["resid_full"] = d.oper + 0.5 * e, d.oper + e
    for how in (*LOSS, "weighted"):
        d[f"resid_{how}"] = d.oper + 0.5 * learned(d, x, d.oper.to_numpy(), how)
    d["simple_mean"] = d[["oper", "last", "normal", "last_year"]].mean(axis=1, skipna=False)
    d["simple_median"] = d[["oper", "last", "normal", "last_year"]].median(axis=1, skipna=False)
    return d


def foundation(d: pd.DataFrame, out: Path) -> pd.DataFrame:
    got = []
    for name in ("chronos2", "timesfm25", "toto2"):
        path = out / f"fm_{name}.parquet"
        if path.exists():
            t = pd.read_parquet(path).melt(["series", "cut"], var_name="h", value_name=name)
            t = t.assign(h=t.h.str[1:].astype(int), cut=pd.PeriodIndex(t.cut, freq="M"))
            d = d.merge(t, on=["series", "cut", "h"], how="left")
            got.append(name)
    d["fm_median"] = d[got].median(axis=1, skipna=False)
    d["fm_mix"] = (d.oper + d.fm_median) / 2
    for name in got:
        d[f"mix_{name}"] = (d.oper + d[name]) / 2
    return d


def carry(d: pd.DataFrame) -> pd.Series:
    """저장분이 팔리는 달만 보유 비용만큼 오른다고 본다: P(t+1) = (P(t)(1+금리) + 창고비) / (1−감모율)."""
    out = d.oper.copy()
    for s, last in OLD_LAST.items():
        crop_year = fold(pd.PeriodIndex(d.cut))
        use = (d.series == s) & (d.month.dt.month <= last) & (d.month.dt.year == crop_year)
        level = np.exp(d.loc[use, "last"].to_numpy())
        for step in range(1, 14):
            on = d.loc[use, "h"].to_numpy() >= step
            level = np.where(on, (level * (1 + RATE / 12) + STORE_COST) / (1 - SHRINK[s]), level)
        out[use] = np.log(level)
    return out


def judge(d: pd.DataFrame, method: str, base: str = "oper") -> dict:
    """1차 기준: 매달 예측 전체로 재고, 12월 초 예측·1~3개월·상위 10%가 0.3%p 넘게 나빠지지 않아야 한다."""
    d = d.dropna(subset=["actual", base, method])
    d = d[d.month.dt.year >= 2013]
    year, e, b = d.month.dt.year, J.ape(d[method], d.actual), J.ape(d[base], d.actual)
    sel, con, old = (year.between(*p).to_numpy() for p in (J.SELECT, J.CONFIRM, J.UNSEEN))
    dec = (d.december & (d.month.dt.year == d.cut.dt.year + 1)).to_numpy()
    near = (d.h <= 3).to_numpy()
    if not con.any():
        return {}
    yearly = pd.Series(e - b)[con].groupby(year.to_numpy()[con]).mean()
    top = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()  # noqa: E731
    low, high = J.block_ci(d.month.astype(str)[con], (e - b)[con])
    gain = b[con].mean() - e[con].mean()
    worse = {"12월 초 예측": e[con & dec].mean() - b[con & dec].mean() if (con & dec).any() else 0.0,
             "1~3개월": e[con & near].mean() - b[con & near].mean(), "상위 10%": top(e[con]) - top(b[con])}
    why = [w for w, bad in (("0.3%p 미만", gain < 0.3), ("나아진 해가 모자람", (yearly < 0).sum() < 4), ("고르는 기간에 기준보다 나쁨", not e[sel].mean() < b[sel].mean()),
                            *((f"{k}이 0.3%p 넘게 나빠짐", v > 0.3) for k, v in worse.items())) if bad]
    dec_all = dec & (year >= 2017).to_numpy()
    return {"method": method, "base": base, "n": int(con.sum()), "seasons": len(yearly), "select_base": b[sel].mean(), "select": e[sel].mean(),
            "confirm_base": b[con].mean(), "confirm": e[con].mean(), "gain_pp": gain, "relative_gain": gain / b[con].mean(),
            "better_years": int((yearly < 0).sum()), "years": len(yearly), "ci_low": low, "ci_high": high,
            "dm_p": J.dm_pvalue(d.month.astype(str)[con], (e - b)[con], lag=11), "unseen_base": b[old].mean() if old.any() else np.nan,
            "unseen": e[old].mean() if old.any() else np.nan, "december_n": int(dec_all.sum()),
            "december_base": b[dec_all].mean() if dec_all.any() else np.nan, "december": e[dec_all].mean() if dec_all.any() else np.nan,
            "december_confirm_base": b[con & dec].mean() if (con & dec).any() else np.nan,
            "december_confirm": e[con & dec].mean() if (con & dec).any() else np.nan, "top10_change": worse["상위 10%"], "why": "; ".join(why)}


def score(d: pd.DataFrame, bundle: str, methods: list[str], primary: str, only=SERIES) -> pd.DataFrame:
    rows = []
    for s in SERIES:
        g = d[d.series == s]
        for m in methods:
            r = judge(g, m)
            if r:
                main = m == primary and s in only
                r["decision"] = ("BACKTEST_PASSED" if main else "EXPERIMENTAL") if not r["why"] else "REJECTED"
                rows.append({"bundle": bundle, "series": s, "primary": main, **r})
    return pd.DataFrame(rows)


# 계절 이탈 -------------------------------------------------------------------------------------------------

FLAT = np.log(1.03)
DEV_FEATURES = ["now_vs_normal", "chg1", "chg3", "chg12", "vol12", "season_size", "last_break", "h"]
THRESHOLDS = (0.5, 0.6, 0.7)


def side(move) -> np.ndarray:
    return np.where(np.abs(move) <= FLAT, 0, np.sign(move))


def livestock_supply(data_dir: Path) -> dict[str, pd.DataFrame]:
    """전년 대비 석 달 합의 변화(로그). known은 한 달 늦게 알려진다고 보고 한 달 민 값이다."""
    kill = pd.read_csv(data_dir / "raw/kmta/slaughter.csv").assign(month=lambda t: pd.PeriodIndex(t.month, freq="M")).set_index("month")
    stock = pd.read_csv(data_dir / "raw/kmta/pork_stock.csv").assign(month=lambda t: pd.PeriodIndex(t.month, freq="M")).groupby(["month", "origin"]).ton.sum().unstack()
    trade = pd.read_csv(data_dir / "factors/import.csv")
    out = {}
    for item, col in (("pork", "pork"), ("beef", "hanwoo")):
        imp = trade[(trade["item"] == item) & (trade.factor == "수입량(전체)")].assign(month=lambda t: pd.PeriodIndex(t.month, freq="M")).set_index("month").value
        t = pd.DataFrame({"slaughter": kill[col], "imports": imp})
        if item == "pork":
            t["stock"] = stock["국내산"]
        t = np.log(t.where(t > 0)).sort_index()
        out[item] = (t - t.shift(12)).rename(columns=lambda c: f"{c}_yoy")
    return out


def deviations(series: dict[str, pd.Series], data_dir: Path) -> pd.DataFrame:
    """달마다 1~3개월 뒤의 계절 규칙(지난 다섯 해 같은 달 움직임의 평균)과 그 이탈."""
    supply, rows = livestock_supply(data_dir), []
    for s, p in series.items():
        p = p[p.index >= "2005-01"]
        step = p.diff()
        for cut in p.index[60:]:
            for h in (1, 2, 3):
                past = np.array([p.get(cut - 12 * k + h, np.nan) - p.get(cut - 12 * k, np.nan) for k in range(1, len(p) // 12)])
                past = past[np.isfinite(past)]
                if len(past) < 3:
                    continue
                mu = past[:5].mean()
                goal = cut + h
                row = {"series": s, "cut": cut, "month": goal, "h": h, "last": p[cut], "actual": p.get(goal, np.nan), "season_move": mu,
                       "season_rate": (side(past) != side(mu)).mean(), "season_size": abs(mu), "chg1": step[cut], "chg3": p[cut] - p.get(cut - 3, np.nan),
                       "chg12": p[cut] - p.get(cut - 12, np.nan), "vol12": step[:cut].iloc[-12:].std(),
                       "now_vs_normal": p[cut] - np.mean([p.get(cut - 12 * k, np.nan) for k in range(1, 6) if cut - 12 * k in p.index]),
                       "last_break": step[cut] - (np.mean([step.get(cut - 12 * k, np.nan) for k in range(1, 4)]))}
                if s in supply:
                    row |= {k: supply[s][k].get(cut - 1, np.nan) for k in supply[s]}
                rows.append(row)
    d = pd.DataFrame(rows)
    d["season"] = d["last"] + d.season_move
    d["broken"] = np.where(d.actual.notna(), side(d.actual - d["last"]) != side(d.season_move), np.nan)
    return d


def gate(d: pd.DataFrame) -> pd.DataFrame:
    """1단계 이탈 확률(로지스틱 등), 2단계 이탈 크기(릿지). 가격마다 따로, 해마다 다시 배운다."""
    out = []
    for s, g in d.groupby("series", sort=False):
        g = g.sort_values(["cut", "h"]).reset_index(drop=True)
        cols = DEV_FEATURES + [c for c in ("slaughter_yoy", "imports_yoy", "stock_yoy") if c in g and g[c].notna().any()]
        x = g[cols].astype(float)
        y = (g.actual - g.season).to_numpy()
        for c in ("p_logit", "p_lgbm", "p_bayes", "p_gam", "size"):
            g[c] = np.nan
        for _, know, test in folds(g):
            if know.sum() < MIN_ROWS or not test.any() or len(np.unique(g.broken[know])) < 2:
                continue
            mean = x[know].mean()
            a, b, t = x[know].fillna(mean).fillna(0), x[test].fillna(mean).fillna(0), g.broken[know].astype(int)
            g.loc[test, "p_logit"] = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(a, t).predict_proba(b)[:, 1]
            g.loc[test, "p_gam"] = make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, extrapolation="constant"),
                                                 LogisticRegression(C=0.05, max_iter=800)).fit(a, t).predict_proba(b)[:, 1]
            g.loc[test, "p_bayes"] = np.clip(make_pipeline(StandardScaler(), BayesianRidge()).fit(a, t).predict(b), 0.02, 0.98)
            tree = lgb.train({"objective": "binary", "num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 20, "verbose": -1, "seed": 0,
                              "num_threads": 2}, lgb.Dataset(a, t), 100)
            g.loc[test, "p_lgbm"] = tree.predict(b)
            g.loc[test, "size"] = ridge_fit(a.to_numpy(), y[know])(b.to_numpy())
        for name, p, cut_at in [("gate", "p_logit", 0.6), *((f"gate_{t}", "p_logit", t) for t in (0.5, 0.7)), ("gate_lgbm", "p_lgbm", 0.6),
                                ("gate_bayes", "p_bayes", 0.6), ("gate_gam", "p_gam", 0.6)]:
            g[name] = np.where(g[p] > cut_at, g.season + g["size"], g.season)
            g.loc[g[p].isna(), name] = np.nan
        out.append(g)
    return pd.concat(out, ignore_index=True)


def score_gate(d: pd.DataFrame, oper: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(oper[[*KEY, "oper"]], on=KEY, how="left")
    rows = []
    for s, g in d.groupby("series", sort=False):
        g = g[g.actual.notna() & g.gate.notna() & g.oper.notna() & (g.month.dt.year >= 2017)]
        for period, (a, b) in (("2017~2021", J.SELECT), ("2022~2026", J.CONFIRM)):
            q = g[g.month.dt.year.between(a, b)]
            broken = q.broken.astype(bool).to_numpy()
            for name, p, t in (("gate", "p_logit", 0.6), ("gate_0.5", "p_logit", 0.5), ("gate_0.7", "p_logit", 0.7), ("gate_lgbm", "p_lgbm", 0.6),
                               ("gate_bayes", "p_bayes", 0.6), ("gate_gam", "p_gam", 0.6)):
                fired = (q[p] > t).to_numpy()
                want, got, rule = side(q.actual - q["last"]), side(q[name] - q["last"]), side(q.season_move)
                brier, ref = (q[p] - broken) ** 2, (q.season_rate - broken) ** 2
                low, high = J.block_ci(q.month.astype(str), (ref - brier).to_numpy())
                rows.append({"series": s, "period": period, "method": name, "n": len(q), "season_wrong": int(broken.sum()), "fired": int(fired.sum()),
                             "precision": broken[fired].mean() if fired.any() else np.nan, "recall": fired[broken].mean() if broken.any() else np.nan,
                             "fixed_share": (got == want)[broken].mean(), "spoiled_share": (got != want)[~broken].mean(),
                             "differs_from_rule": (got != rule).mean(), "hit_rule": (rule == want).mean(), "hit": (got == want).mean(),
                             "brier": brier.mean(), "brier_season": ref.mean(), "bss": 1 - brier.mean() / ref.mean(), "brier_gain_low": low, "brier_gain_high": high,
                             "auc": roc_auc_score(broken, q[p]) if 0 < broken.sum() < len(q) else np.nan,
                             "mape": J.ape(q[name], q.actual).mean(), "mape_season": J.ape(q.season, q.actual).mean(), "mape_oper": J.ape(q.oper, q.actual).mean(),
                             "top10": np.sort(J.ape(q[name], q.actual))[-max(1, len(q) // 10):].mean(),
                             "top10_oper": np.sort(J.ape(q.oper, q.actual))[-max(1, len(q) // 10):].mean()})
    return pd.DataFrame(rows)


def oracle(d: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """돼지·한우 1~3개월: 운영 오차를 '목표 달의 실제 도축·수입'(미리 알 수 없는 값)으로 고친 상한과, 그때 아는 값으로 고친 것."""
    supply, rows = livestock_supply(data_dir), []
    for s in ("pork", "beef"):
        g = d[(d.series == s) & (d.h <= 3)].reset_index(drop=True)
        t = supply[s].rolling(1).mean()
        sets = {"미래 실제 수입": [("imports_yoy", "future")], "미래 실제 도축": [("slaughter_yoy", "future")],
                "미래 실제 수입+도축": [("imports_yoy", "future"), ("slaughter_yoy", "future")],
                "지금 아는 수입+도축": [("imports_yoy", "known"), ("slaughter_yoy", "known")]}
        y = (g.actual - g.oper).to_numpy()
        for name, use in sets.items():
            x = np.column_stack([[t[c].get(m if when == "future" else cut - 1, np.nan) for m, cut in zip(g.month, g.cut)] for c, when in use])
            fix = np.zeros(len(g))
            for _, know, test in folds(g):
                if know.sum() >= 48 and test.any():
                    fix[test] = ridge_fit(x[know], y[know])(x[test])
            g["fixed"] = g.oper + fix
            r = judge(g.assign(december=False), "fixed")
            rows.append({"series": s, "information": name, **{k: r[k] for k in ("n", "select_base", "select", "confirm_base", "confirm", "relative_gain", "better_years", "ci_high")}})
    return pd.DataFrame(rows)


def risk(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """운영 예측이 크게 틀릴지(그때까지 같은 가격·거리 묶음의 절대 오차 상위 20%)를 미리 알 수 있는가."""
    d = d[d.oper.notna() & d.actual.notna()].copy()
    models = [c for c in ("oper", "last", "normal", "last_year", "chronos2", "timesfm25", "toto2") if c in d]
    d["disagree"] = d[models].std(axis=1)
    d["far"], d["abs_error"] = (d["last"] - d.normal_now).abs(), (d.oper - d.actual).abs()
    d["lead"] = np.select([d.h <= 3, d.h <= 6], ["1~3", "4~6"], "7~")
    d["big"], d["p"], d["wide80"], d["plain80"] = np.nan, np.nan, np.nan, np.nan
    x = np.log(d[["disagree", "far"]].clip(lower=1e-3)).assign(h=d.h / 12, vol=d.groupby("series")["last"].transform(lambda v: v.rolling(60, min_periods=10).std()))
    for s in SERIES:
        x[s] = (d.series == s).astype(float)
    x = x.fillna(x.mean())
    group = d.series + d.lead
    for _, know, test in folds(d):
        if know.sum() < 200:
            continue
        limit = d[know].groupby(group[know]).abs_error.quantile(0.8)
        big = d.abs_error > group.map(limit)
        d.loc[test, "big"] = big[test].astype(float)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(x[know], big[know])
        d.loc[test, "p"] = m.predict_proba(x[test])[:, 1]
        inside = m.predict_proba(x[know])[:, 1]
        high = np.quantile(inside, 0.8)
        d.loc[test, "plain80"] = (d.abs_error[test] <= group[test].map(limit)).astype(float)
        by = {}
        for flag in (True, False):
            sub = know.copy()
            sub[know] = (inside > high) == flag
            by[flag] = d[sub].groupby(group[sub]).abs_error.quantile(0.8)
        flags = d.p[test] > high
        width = np.where(flags, group[test].map(by[True]), group[test].map(by[False]))
        d.loc[test, "wide80"] = (d.abs_error[test] <= np.where(np.isfinite(width), width, group[test].map(limit))).astype(float)
        d.loc[test, "flag"] = flags.astype(float)
    q = d[d.p.notna() & (d.month.dt.year >= 2017)]
    rows = []
    for s, g in [*q.groupby("series", sort=False), ("all", q)]:
        for period, (a, b) in (("2017~2021", J.SELECT), ("2022~2026", J.CONFIRM)):
            t = g[g.month.dt.year.between(a, b)]
            big, flag = t.big.astype(bool), t.flag.astype(bool)
            rows.append({"series": s, "period": period, "n": len(t), "big_share": big.mean(), "flag_share": flag.mean(), "precision": big[flag].mean(),
                         "recall": flag[big].mean(), "auc": roc_auc_score(big, t.p) if big.nunique() > 1 else np.nan, "plain80": t.plain80.mean(),
                         "wide80": t.wide80.mean(), "plain80_when_flag": t.plain80[flag].mean(), "wide80_when_flag": t.wide80[flag].mean()})
    return pd.DataFrame(rows), d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    series = prices(args.data_dir)
    d = foundation(load(args.out), args.out)
    d = panel(d, series)
    d["carry"] = carry(d)
    fm = [c for c in d if c in ("chronos2", "timesfm25", "toto2") or c.startswith("mix_")]
    panel_methods = [c for c in d if c.startswith(("ridge_", "lgbm_", "resid_", "simple_"))]
    judged = pd.concat([score(d, "R4-PANEL", panel_methods, "resid_panel"), score(d, "R4-FM", ["fm_mix", "fm_median", *fm], "fm_mix", ("beef", "pork")),
                        score(d[d.series.isin(OLD_LAST)], "R4-STORE", ["carry"], "carry")], ignore_index=True)
    judged.round(4).to_csv(args.out / "monthly_judge.csv", index=False)
    text = lambda t: t.assign(cut=t.cut.astype(str), month=t.month.astype(str))  # noqa: E731
    g = gate(deviations(series, args.data_dir))
    text(g).to_parquet(args.out / "deviation.parquet", index=False)
    score_gate(g, d).round(4).to_csv(args.out / "deviation_judge.csv", index=False)
    oracle(d, args.data_dir).round(4).to_csv(args.out / "oracle.csv", index=False)
    table, scored = risk(d)
    table.round(4).to_csv(args.out / "risk.csv", index=False)
    d = d.merge(scored[[*KEY, "p", "disagree"]].rename(columns={"p": "risk_probability"}), on=KEY, how="left")
    text(d).to_parquet(args.out / "monthly4.parquet", index=False)


if __name__ == "__main__":
    main()
