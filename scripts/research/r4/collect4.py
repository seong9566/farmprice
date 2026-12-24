"""4차 결과를 모은다: 강건성, 다중 비교 보정, 기간별 표, 큰 오차, 실험 기록(experiments_r4.jsonl).

    python scripts/research/r4/collect4.py --out data/processed/research-r4   # 다른 시험이 모두 끝난 뒤, 약 20초
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import judge4 as J  # noqa: E402
import registry as R3  # noqa: E402

ROOT = Path(__file__).parents[3]
LEDGER = ROOT / "docs/research/round4/experiments_r4.jsonl"
DECISIONS = ("BASELINE", "EXPERIMENTAL", "REJECTED", "INCONCLUSIVE", "BACKTEST_PASSED", "HISTORICALLY_RECHECKED", "SHADOW", "LIVE_VALIDATED", "PRODUCTION_READY", "PRODUCTION")
EXTRA = ("holm_p", "bh_q", "robustness")
HYPOTHESIS = {
    "R4-NOW": "이미 조사된 날을 공식 방식으로 더하고 남은 날만 예측하면 당월 오차가 준다",
    "R4-NOWREST": "남은 날의 평균은 최근 가격 유지보다 평균·추세·계절·릿지로 더 잘 맞는다",
    "R4-SHORT": "운영, 현재 가격, 릿지, LightGBM, 계절을 배운 무게로 섞으면 다음 달~석 달과 7·30일 오차가 준다",
    "R4-SPACE": "도시 사이 격차와 도시별 움직임에 5개 도시 평균에 없는 앞선 정보가 있다",
    "R4-PANEL": "일곱 가격의 운영 오차를 함께 배우면 연말 고정·월 예측 오차가 준다",
    "R4-FM": "시계열 기반 모델 셋의 중앙값을 운영과 반씩 섞으면 한우·돼지 월 오차가 준다",
    "R4-STORE": "저장분이 팔리는 달의 가격은 보유 비용만큼 오른다",
    "R4-REV": "월보의 가장 새 생산 전망을 운영 식에 넣으면 햇작물 가격 오차가 준다",
    "R4-DEV": "계절 규칙이 틀릴 때를 미리 알아 고치면 방향과 가격이 나아진다",
    "R4-ORACLE": "미래의 실제 수입·도축을 미리 알면 가격 오차가 상대 5% 이상 준다(자료를 새로 구할지 정하는 상한)",
    "R4-RISK": "운영 예측이 크게 틀릴 때를 모델 불일치와 평년 편차로 미리 알 수 있다",
    "R4-STORESIM": "가격만으로 재고를 되찾을 수 있다(가정한 저장 모형의 모의실험)",
    "R4-UNC": "지난 오차 분포로 만든 80% 범위의 포함률이 75~85%이고 방향 확률이 계절 빈도보다 낫다",
}
FEATURES = {"R4-NOW": "그달 조사된 가격, 남은 조사일 수, 최근 움직임, 지난 5년 같은 때 움직임", "R4-NOWREST": "위와 같음", "R4-SHORT": "일별 가격 특징 17개, 운영 값",
            "R4-SPACE": "일별 특징 + 도시 격차 5, 도시별 7·14일 변화 10", "R4-PANEL": "현재-평년, 현재-운영, 1·3·12개월 움직임, 생산 계산값, 거리, 품목",
            "R4-FM": "월 가격만", "R4-STORE": "현재 가격, 창고비 7.5원/kg/월, 금리 4%, 감모율", "R4-REV": "농업관측 월보 재배면적 × 단수(발표일 기준)",
            "R4-DEV": "평년 편차, 1·3·12개월 움직임, 변동성, 도축·수입·재고 전년 대비", "R4-ORACLE": "미래의 실제 도축·수입(실제로는 모르는 값)",
            "R4-RISK": "모델 불일치, 평년 편차, 변동성, 거리", "R4-STORESIM": "모의 가격", "R4-UNC": "앞선 다섯 해 표본 밖 오차"}
LEAK = "예측일까지 공개된 자료만 쓰고 정답이 나온 표본만 배움. 자동 시험 tests/test_research_r4.py, 독립 감사 3절"
SPAN = {"current_month": 30, "next_calendar_month": 30, "month_2": 60, "month_3": 90, "d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "avg7": 7, "avg30": 30}


def yearly(d: pd.DataFrame, method: str, base: str) -> pd.Series:
    d = d.dropna(subset=["actual", method, base])
    return pd.Series(J.ape(d[method], d.actual) - J.ape(d[base], d.actual), d.index).groupby(d.date.dt.year).mean()


def robustness(out: Path) -> pd.DataFrame:
    """주 후보(당월, 다음 달~, 7·30일)를 다른 잣대로 본 값. 판정에는 쓰지 않는다."""
    now, short, rows = pd.read_parquet(out / "now.parquet").assign(target="current_month"), pd.read_parquet(out / "short.parquet"), []
    jobs = [(g, i, "current_month", "now_ridge", ("oper", "mtd7", "m_last")) for i, g in now.groupby("item", sort=False)]
    jobs += [(g, i, t, "stack", (("oper", "last", "equal") if t in ("next_calendar_month", "month_2", "month_3") else ("last", "equal")))
             for (i, t), g in short.groupby(["item", "target"], sort=False) if t not in ("d1", "d3", "d14")]
    for g, item, target, method, bases in jobs:
        monthly = "month" in target
        for base in bases:
            main, other = (g[g.refresh], g) if monthly else (g, g[g.refresh])
            r = J.compare(main, method, base, SPAN[target])
            o = J.compare(other, method, base, SPAN[target])
            con = main[main.date.dt.year.between(*J.CONFIRM)]
            best = yearly(con, method, base).idxmin()
            k = J.compare(main[main.date.dt.year != best], method, base, SPAN[target])
            need_rel, need_pp = J.small(k["confirm_base"])
            rows.append({"item": item, "target": target, "method": method, "base": base, "goal_months": con.dropna(subset=["actual", method, base]).goal.nunique(),
                         "confirm_base": r["confirm_base"], "confirm": r["confirm"], "gain_pp": r["gain_pp"], "ci_high": r["ci_high"], "best_year": best,
                         "drop_best_gain_pp": k["gain_pp"], "drop_best_relative": k["relative_gain"], "drop_best_ci_high": k["ci_high"],
                         "drop_best_ok": k["relative_gain"] >= need_rel and k["gain_pp"] >= need_pp and k["ci_high"] < 0,
                         "other_scope": "every_day" if monthly else "refresh", "other_gain_pp": o["gain_pp"], "other_better_years": o["better_years"], "other_ok": not o["why"]})
    return pd.DataFrame(rows)


def strength(r: pd.DataFrame, holm: float) -> str:
    """통과한 주 후보의 근거 강도. 계획에 없던 잣대라 판정과 따로 적는다."""
    main = r[~r.base.isin(["equal", "m_last"])]
    points = [holm <= 0.1, bool(main.drop_best_ok.all()), bool(main.other_ok.all())]
    text = [w for w, ok in zip(("다중 비교 뒤 유의하지 않음", "가장 좋은 한 해를 빼면 기준 미달", "다른 날짜 집합에서는 기준 미달"), points) if not ok]
    return ("강함" if all(points) else "중간" if sum(points) == 2 else "약함") + (f"({', '.join(text)})" if text else "")


def row(bundle: str, name: str, **v) -> dict:
    out = dict.fromkeys(R3.FIELDS) | {"experiment_id": f"{bundle}-{name}", "research_round": "R4", "hypothesis": HYPOTHESIS[bundle], "feature_set": FEATURES[bundle],
                                       "dataset_version": "자료 마감 2026-12-22(일별), 2026-11(월)", "leakage_check": LEAK, "selection_period": "2017~2021",
                                       "evaluation_period": "2022~2026", "price_type": "도매"} | dict.fromkeys(EXTRA) | v
    if set(out) != {*R3.FIELDS, *EXTRA} or out["decision"] not in DECISIONS:
        raise ValueError(f"칸이나 판정이 잘못됐습니다: {out['experiment_id']}")
    return R3.clean(out)


def judged(t: pd.DataFrame, bundle: str, target, scope: str = "") -> list[dict]:
    rows = []
    for r in t.to_dict("records"):
        goal = r.get("target", target)
        item = r.get("item") or r.get("series")
        rows.append(row(bundle, "-".join(str(x) for x in (item, goal, r.get("scope") or scope, r["method"], "vs", r["base"]) if x), commodity=item, forecast_horizon=goal,
                        algorithm=r["method"], baseline=r["base"], sample_count=r["n"], independent_period_count=r.get("windows", r.get("seasons")),
                        baseline_metrics={"MAPE_select": r["select_base"], "MAPE_confirm": r["confirm_base"], "MAPE_2013_2016": r.get("unseen_base")},
                        candidate_metrics={"MAPE_select": r["select"], "MAPE_confirm": r["confirm"], "MAPE_2013_2016": r.get("unseen"), "better_years": r["better_years"],
                                           "years": r["years"], "worst_year": r.get("worst_year"), "primary": bool(r.get("primary", False)), "dm_p": r.get("dm_p")},
                        improvement_pp=r["confirm_base"] - r["confirm"], relative_improvement=r["relative_gain"], confidence_interval=[r["ci_low"], r["ci_high"]],
                        training_period="해마다 1월 1일(월 모델은 전년 11월 가격)까지 정답이 나온 자료", decision=r["decision"], failure_reason=r["why"] or None))
    return rows


def experiments(out: Path, robust: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    read = lambda n: pd.read_csv(out / f"{n}.csv", keep_default_na=True).assign(why=lambda t: t.why.fillna("") if "why" in t else "")  # noqa: E731
    now, rest, short, month, rev = (read(n) for n in ("now_judge", "now_rest_judge", "short_judge", "monthly_judge", "revision_judge"))
    rows = judged(now, "R4-NOW", "current_month") + judged(rest, "R4-NOWREST", "remaining_days")
    for b, g in short.groupby("bundle"):
        rows += judged(g, b, None)
    for b, g in month.groupby("bundle"):
        rows += judged(g, b, "1~13개월")
    rev["scope"] = rev.scope.map({"보고서가 나온 예측": "all", "그중 햇작물 달(7~12월)": "new_crop"})
    rows += judged(rev.assign(primary=(rev.method == "rev_prod") & (rev.scope == "all")), "R4-REV", "그해 12월까지")
    dev = pd.read_csv(out / "deviation_judge.csv")
    for (s, m), g in dev.groupby(["series", "method"], sort=False):
        a, b = (g[g.period == p].iloc[0] for p in ("2017~2021", "2022~2026"))
        price = a.mape < a.mape_oper and b.mape_oper - b.mape >= 0.3
        way = b.brier_gain_low > 0
        both = way and a.brier_gain_low > 0
        rows.append(row("R4-DEV", f"{s}-1~3개월-{m}", commodity=s, forecast_horizon="1~3개월", algorithm=m, baseline="운영(가격), 계절 빈도(방향)", sample_count=int(b.n),
                        independent_period_count=5, baseline_metrics={"MAPE_confirm": b.mape_oper, "MAPE_season_rule": b.mape_season, "hit_rule": b.hit_rule, "brier": b.brier_season},
                        candidate_metrics={"MAPE_select": a.mape, "MAPE_confirm": b.mape, "hit": b.hit, "brier": b.brier, "bss": b.bss, "bss_select": a.bss, "auc": b.auc,
                                           "precision": b.precision, "recall": b.recall, "fixed_share": b.fixed_share, "spoiled_share": b.spoiled_share, "primary": m == "gate"},
                        improvement_pp=b.mape_oper - b.mape, relative_improvement=1 - b.mape / b.mape_oper, confidence_interval=[b.brier_gain_low, b.brier_gain_high],
                        decision="EXPERIMENTAL" if price or way else "REJECTED",
                        failure_reason="; ".join(w for w, bad in (("가격은 운영보다 나쁨", not price), ("방향 확률이 계절 빈도보다 낫다고 할 수 없음", not way),
                                                                  ("고르는 기간에는 방향 이득이 확인되지 않음", way and not both)) if bad) or None))
    for r in pd.read_csv(out / "oracle.csv").itertuples():
        rows.append(row("R4-ORACLE", f"{r.series}-{r.information.replace(' ', '')}", commodity=r.series, forecast_horizon="1~3개월", algorithm=r.information, baseline="oper",
                        sample_count=r.n, baseline_metrics={"MAPE_select": r.select_base, "MAPE_confirm": r.confirm_base}, candidate_metrics={"MAPE_select": r.select, "MAPE_confirm": r.confirm},
                        improvement_pp=r.confirm_base - r.confirm, relative_improvement=r.relative_gain, decision="REJECTED", failure_reason="상대 개선 5% 미만",
                        next_hypothesis="수출국 선적 통계는 새로 구하지 않는다"))
    for r in pd.read_csv(out / "risk.csv").itertuples():
        rows.append(row("R4-RISK", f"{r.series}-{r.period}", commodity=r.series, forecast_horizon="1~13개월", algorithm="로지스틱", baseline="무작위(AUC 0.5)", evaluation_period=r.period,
                        sample_count=r.n, baseline_metrics={"big_share": r.big_share, "coverage80": r.plain80},
                        candidate_metrics={"auc": r.auc, "precision": r.precision, "recall": r.recall, "coverage80": r.wide80}, decision="REJECTED" if r.auc < 0.6 else "EXPERIMENTAL",
                        failure_reason="AUC 0.6 미만" if r.auc < 0.6 else None))
    for r in pd.read_csv(out / "storage_sim.csv").itertuples():
        rows.append(row("R4-STORESIM", f"수요{r.demand_sd}", algorithm="경쟁적 저장 모의실험", candidate_metrics={"r2_stock_from_price": r.r2_stock_from_price}, decision="INCONCLUSIVE",
                        evaluation_period="모의", leakage_check=None, failure_reason="재고 원자료가 없어 실제 시장에서 확인할 수 없음"))
    unc = pd.read_csv(out / "uncertainty.csv").query("period == '2022~2026'")
    for r in unc.itertuples():
        good = 75 <= r.coverage80 <= 85
        rows.append(row("R4-UNC", f"{r.item}-{r.target}-{r.method}-{r.interval}", commodity=r.item, forecast_horizon=r.target, algorithm=f"{r.method}+{r.interval}", baseline="계절 빈도(방향)",
                        sample_count=r.n, baseline_metrics={"hit": r.season_hit, "brier": r.brier_season},
                        candidate_metrics={"coverage80": r.coverage80, "worst_year_coverage": r.worst_year_coverage, "width_pct": r.width_pct, "interval_score": r.interval_score,
                                           "hit": r.hit, "brier": r.brier, "bss": r.bss}, confidence_interval=[r.brier_gain_low, r.brier_gain_high],
                        decision="EXPERIMENTAL" if good and r.brier_gain_low > 0 else "REJECTED",
                        failure_reason="; ".join(w for w, bad in (("포함률이 75~85% 밖", not good), ("방향 확률이 계절 빈도보다 낫다고 할 수 없음", r.brier_gain_low <= 0)) if bad) or None))

    # 다중 비교: 기준이 여럿이면 가장 큰 p값
    main, aux = {}, {}
    for x in rows:
        m = x["candidate_metrics"] or {}
        if m.get("dm_p") is None:
            continue
        key = x["experiment_id"].rsplit("-vs-", 1)[0]
        box = main if m["primary"] else aux
        box[key] = max(box.get(key, 0), m["dm_p"])
    holm, q = J.holm(main), J.bh(aux)
    table = []
    for x in rows:
        key = x["experiment_id"].rsplit("-vs-", 1)[0]
        x["holm_p"], x["bh_q"] = (None if v is None else round(v, 4) for v in (holm.get(key), q.get(key)))
        if x["decision"] in ("BACKTEST_PASSED", "HISTORICALLY_RECHECKED", "INCONCLUSIVE") and key in holm:
            t = robust[(robust["item"] == x["commodity"]) & (robust.target == x["forecast_horizon"]) & (robust.method == x["algorithm"])]
            x["robustness"] = strength(t, holm[key])
            table.append({"item": x["commodity"], "target": x["forecast_horizon"], "method": x["algorithm"], "base": x["baseline"], "base_mape": x["baseline_metrics"]["MAPE_confirm"],
                          "mape": x["candidate_metrics"]["MAPE_confirm"], "holm_p": x["holm_p"], "decision": x["decision"], "strength": x["robustness"]})
    ids = [x["experiment_id"] for x in rows]
    twice = {i for i in ids if ids.count(i) > 1}
    if twice:
        raise ValueError(f"같은 실험 번호: {sorted(twice)[:5]}")
    return rows, pd.DataFrame(table)


def horizons(out: Path) -> pd.DataFrame:
    """품목 × 기간의 2022~2026년 MAPE. 일 단위는 모든 조사일, 다음 달은 갱신일, 그 뒤는 매달 초 예측이다."""
    short, m, rows = pd.read_parquet(out / "short.parquet"), pd.read_parquet(out / "monthly4.parquet"), []
    name = {"onion": "onion", "garlic": "clove", "apple": "apple", "pear": "pear"}
    for (item, target), g in short[short.date.dt.year.between(*J.CONFIRM)].groupby(["item", "target"], sort=False):
        if target in ("month_2", "month_3"):
            continue
        monthly = target == "next_calendar_month"
        q = g[g.refresh] if monthly else g
        base = "oper" if monthly else "last"
        q = q.dropna(subset=["actual", "last", "stack", base])
        met = J.metrics(q["stack"], q.actual, q.now)
        rows.append({"series": name[item], "horizon": target, "n": len(q), "current": J.ape(q[base], q.actual).mean(), "current_method": "운영" if monthly else "현재 가격",
                     "last": J.ape(q["last"], q.actual).mean(), "r4": met["mape"], "r4_method": "stack", **{k: met[k] for k in ("median_ape", "p90_ape", "top10_mape", "rmse", "wape", "bias_pct")}})
    m["year"] = m.month.str[:4].astype(int)
    for (s, h), g in m[m.year.between(*J.CONFIRM) & m.h.isin([2, 3, 6, 12])].groupby(["series", "h"], sort=False):
        if h == 2 and s in name.values():
            continue  # 다음 달은 일별 갱신 값이 있다
        q = g.dropna(subset=["actual", "oper", "resid_panel"])
        met = J.metrics(q.oper, q.actual, q["last"])
        rows.append({"series": s, "horizon": {2: "next_calendar_month", 3: "month_3", 6: "month_6", 12: "month_12"}[h], "n": len(q), "current": met["mape"], "current_method": "운영(월초)",
                     "last": J.ape(q["last"], q.actual).mean(), "r4": J.ape(q.resid_panel, q.actual).mean(), "r4_method": "resid_panel(탈락)",
                     **{k: met[k] for k in ("median_ape", "p90_ape", "top10_mape", "rmse", "wape", "bias_pct")}})
    return pd.DataFrame(rows)


def yearahead(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """12월 초 고정 예측: 품목별 오차와 개별 예측."""
    m = pd.read_parquet(out / "monthly4.parquet")
    d = m[m.december & (m.month.str[:4].astype(int) == m.cut.str[:4].astype(int) + 1) & (m.month >= "2017")].dropna(subset=["actual", "oper"]).copy()
    d["year"], cols = d.month.str[:4].astype(int), ["oper", "last", "normal", "last_year", "resid_panel", "fm_mix", "chronos2", "timesfm25", "toto2", "carry"]
    rows = []
    for s, g in d.groupby("series", sort=False):
        e = J.ape(g.oper, g.actual)
        by = pd.Series(e, g.year).groupby(level=0).mean()
        rows.append({"series": s, "n": len(g), **{c: J.ape(g[c], g.actual).mean() for c in cols if g[c].notna().any()}, "oper_2017_2021": e[g.year <= 2021].mean(),
                     "oper_2022_2026": e[g.year >= 2022].mean(), "worst_year": by.idxmax(), "worst_year_mape": by.max(), "bias_pct": ((np.exp(g.oper - g.actual) - 1) * 100).mean(),
                     "direction3": J.metrics(g.oper, g.actual, g["last"])["direction3"]})
    return pd.DataFrame(rows), d


def large_errors(out: Path, year: pd.DataFrame) -> pd.DataFrame:
    """12월 초 고정 예측과 다음 달 예측에서 품목마다 오차가 가장 큰 10%."""
    short = pd.read_parquet(out / "short.parquet").query("target == 'next_calendar_month' and refresh")
    short = short[short.date.dt.year.between(*J.CONFIRM)].dropna(subset=["actual", "oper", "stack"])
    rows = []
    for s, g in year.groupby("series", sort=False):
        g = g.assign(ape=J.ape(g.oper, g.actual), other=J.ape(g.resid_panel, g.actual)).nlargest(max(1, len(g) // 10), "ape")
        rows += [{"forecast": "12월 초 고정", "series": s, "origin": r.cut, "goal": r.month, "actual": np.exp(r.actual), "oper": np.exp(r.oper), "candidate": np.exp(r.resid_panel),
                  "candidate_name": "resid_panel", "oper_ape": r.ape, "candidate_ape": r.other} for r in g.itertuples()]
    for s, g in short.groupby("item", sort=False):
        g = g.assign(ape=J.ape(g.oper, g.actual), other=J.ape(g["stack"], g.actual)).nlargest(max(1, len(g) // 10), "ape")
        rows += [{"forecast": "다음 달", "series": s, "origin": str(r.date.date()), "goal": r.goal, "actual": np.exp(r.actual), "oper": np.exp(r.oper), "candidate": np.exp(r.stack),
                  "candidate_name": "stack", "oper_ape": r.ape, "candidate_ape": r.other} for r in g.itertuples()]
    return pd.DataFrame(rows)


def surges(out: Path) -> pd.DataFrame:
    """실제 가격이 기준일보다 10%·20% 넘게 움직인 때만 본 오차. 끝난 뒤에야 아는 조건이라 설명용이다."""
    short, rows = pd.read_parquet(out / "short.parquet"), []
    short = short[short.date.dt.year.between(*J.CONFIRM) & short.target.isin(["next_calendar_month", "d30", "avg30"])]
    for (item, target), g in short.groupby(["item", "target"], sort=False):
        base = "oper" if "month" in target else "last"
        q = (g[g.refresh] if "month" in target else g).dropna(subset=["actual", base, "stack"])
        move = q.actual - q.now
        for name, use in (("±10% 안", move.abs() <= np.log(1.1)), ("10% 넘게 오름", move > np.log(1.1)), ("10% 넘게 내림", move < -np.log(1.1)), ("20% 넘게 움직임", move.abs() > np.log(1.2))):
            if use.sum() >= 10:
                rows.append({"item": item, "target": target, "state": name, "n": int(use.sum()), "goal_months": q.goal[use].nunique(), "base": J.ape(q[base], q.actual)[use.to_numpy()].mean(),
                             "stack": J.ape(q["stack"], q.actual)[use.to_numpy()].mean()})
    t = pd.DataFrame(rows)
    return t.assign(relative_gain=1 - t["stack"] / t.base)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    save = lambda t, n: t.round(4).to_csv(out / f"{n}.csv", index=False)  # noqa: E731
    robust = robustness(out)
    save(robust, "robustness")
    rows, passed = experiments(out, robust)
    LEDGER.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    save(passed, "passed")
    save(horizons(out), "horizons")
    summary, year = yearahead(out)
    save(summary, "yearahead_summary")
    save(large_errors(out, year), "large_errors")
    save(surges(out), "surges")
    print(len(rows), pd.Series([r["decision"] for r in rows]).value_counts().to_dict())
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    for n in ("passed", "robustness", "horizons", "yearahead_summary", "surges"):
        print(n, pd.read_csv(out / f"{n}.csv").round(2).to_string(), sep="\n")


if __name__ == "__main__":
    main()
