"""3차 결과 표를 읽어 실험 기록(experiments_r3.jsonl)과 요약(r3_summary.json)을 만든다. 채점은 하지 않는다.

    python scripts/research/r3/record_r3.py --out data/processed/research-r3

주 후보의 p값은 묶음 전체에서 Holm 방식으로 고쳐 함께 적는다. 다른 기간에서 확인된 통과 후보는 INDEPENDENTLY_CONFIRMED로 올린다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import judge3 as J3  # noqa: E402
import registry as R  # noqa: E402

DATA = "research-r3 (기준 커밋 18cd1ff, 자료 마감 2026-12-22)"
LEAK = "예측한 날까지의 자료만 사용, 정답이 나온 표본만 학습(tests/test_research_r3.py)"
ORDER = ["REJECTED", "INCONCLUSIVE", "EXPERIMENTAL", "BACKTEST_PASSED"]


def from_judge(e: pd.DataFrame, bundle: str, hypothesis: dict[str, str], price: str, evaluation: str, training: str,
               selection: str | None = "2017-2021", feature: str = "가격 특징(2차 묶음 A)") -> list[dict]:
    rows = []
    for r in e.itertuples():
        rows.append(R.row(f"{bundle}-{r.item.upper()}-{r.target}-{r.method}" + (f"-vs-{r.base}" if getattr(r, "multi", False) else ""),
                          hypothesis=hypothesis.get(r.method, hypothesis.get("*", "")), commodity=r.item, price_type=price,
                          forecast_horizon=r.target, dataset_version=DATA, feature_set=feature, algorithm=r.method, baseline=r.base,
                          training_period=training, selection_period=selection, evaluation_period=evaluation, sample_count=int(r.n),
                          independent_period_count=int(r.windows), baseline_metrics={"MAPE": r.confirm_base, "select_MAPE": r.select_base},
                          candidate_metrics={"MAPE": r.confirm, "select_MAPE": r.select, "tail_change": r.tail_change, "better_years": r.better_years,
                                             "years": r.years}, improvement_pp=r.gain_pp, relative_improvement=r.relative_gain,
                          confidence_interval={"block_bootstrap_90_pp": [r.ci_low, r.ci_high], "dm_p": r.dm_p, "holm_p": getattr(r, "holm_p", None)},
                          leakage_check=LEAK, decision=r.decision, failure_reason=(r.why or None) if isinstance(r.why, str) else None,
                          evidence=getattr(r, "evidence", None), next_hypothesis=getattr(r, "next", None)))
    return rows


def worst(decisions) -> str:
    return min(decisions, key=ORDER.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out, rows, summary = args.out, [], {}
    read = lambda name: pd.read_csv(out / name)  # noqa: E731

    # 기준 재현
    base = read("baseline_metrics.csv")
    for r in base.itertuples():
        rows.append(R.row(f"R3-BASE-{r.series}-yearahead", hypothesis="운영 모델의 연말 고정 예측을 운영 코드로 다시 만든다(한우·돼지는 12월 목표 포함)",
                          commodity=r.series, price_type="도매", forecast_horizon="1~12개월(전년 12월 초 예측)", dataset_version=DATA,
                          algorithm="production", baseline="현재 가격 유지", evaluation_period=r.months, sample_count=int(r.rows),
                          baseline_metrics={"MAPE_current_price": r.current_price_baseline, "MAPE_same_month_last_year": r.same_month_last_year_baseline},
                          candidate_metrics={"MAPE": r.R3_CORRECTED_BASELINE, "R2_LEGACY_reported": r.R2_LEGACY_reported, "R2_csv": r.R2_csv_recomputed,
                                             "2017_2021": r.years_2017_2021, "2022_2026": r.years_2022_2026, "worst_year": r.worst_year,
                                             "worst_year_MAPE": r.worst_year_mape, "bias_pct": r.bias_pct}, leakage_check=LEAK, decision="BASELINE"))
    summary["baseline"] = base.round(2).to_dict("records")

    # 방향
    d = read("direction_value.csv")
    for r in d[d.scope.isin(["all", "C confidence>=0.7"]) & (d.n > 0)].itertuples():
        rows.append(R.row(f"R3-DIR-{r.item.upper()}-{'all' if r.scope == 'all' else 'conf70'}",
                          hypothesis="1차의 월별 방향 확률이 같은 예측의 계절 규칙보다 더 안다", commodity=r.item, price_type="도매",
                          forecast_horizon="1~12개월, 3분류(±3%)", dataset_version=DATA, algorithm="direction_probability", baseline="season_rule",
                          evaluation_period="2017-2026", sample_count=int(r.n), independent_period_count=int(r.goal_months),
                          baseline_metrics={"accuracy": r.season_acc, "brier": r.brier_season}, candidate_metrics={
                              "accuracy": r.model_acc, "brier": r.brier_model, "disagree": r.disagree, "disagree_model_acc": r.disagree_model_acc},
                          improvement_pp=r.acc_gap_pp, relative_improvement=r.bss_vs_season,
                          confidence_interval={"brier_gain_90": [r.brier_gain_low90, r.brier_gain_high90], "mcnemar_p": r.mcnemar_p,
                                               "disagree_acc_95": [getattr(r, "disagree_low95", None), getattr(r, "disagree_high95", None)]},
                          leakage_check=LEAK, decision="EXPERIMENTAL" if r.knows_more else "REJECTED",
                          failure_reason=None if r.knows_more else "계절 규칙과 다른 예측에서 모델이 50%보다 낫다고 할 수 없거나 Brier 개선 구간이 0을 포함"))
    summary["direction"] = d[d.scope.isin(["all", "C confidence>=0.7", "next_calendar_month(h=2)"])][
        ["item", "scope", "n", "model_acc", "season_acc", "disagree", "disagree_model_acc", "bss_vs_season", "knows_more"]].round(3).to_dict("records")

    # 이번 달 추정, 반반 결합, 새 가설 1: Holm은 주 후보 전체에서
    m = read("monthly_mix_judge.csv")
    m = m[m.scope == "refresh_shown"].copy()
    new = read("new_r3_crops_judge.csv")
    new = new[new.method.isin(["tri_mix", "ai_daily", "oper_ai"])].assign(bundle="R3-NEW1")
    ls_ = read("livestock_daily_r3_judge.csv")
    reg = read("regime_r3_judge.csv")
    pork = read("new_r3_pork_judge.csv")
    primaries = {}
    for name, t in (("NOW/MIX", m), ("NEW1", new), ("LS", ls_), ("REGIME", reg), ("NEW2", pork)):
        for r in t[t.primary].itertuples():
            primaries[f"{name}:{r.item}:{r.target}:{r.method}:{r.base}"] = r.dm_p
    adjusted = J3.holm(primaries)
    for name, t in (("NOW/MIX", m), ("NEW1", new), ("LS", ls_), ("REGIME", reg), ("NEW2", pork)):
        t["holm_p"] = [adjusted.get(f"{name}:{r.item}:{r.target}:{r.method}:{r.base}") if r.primary else None for r in t.itertuples()]
    unseen = read("monthly_mix_unseen.csv").set_index(["bundle", "item", "target", "method"])
    check = read("official_check.csv")
    notes = []
    for i, r in m.iterrows():
        u = unseen.loc[(r.bundle, r["item"], r.target, r.method)]
        c = check[(check["item"] == r["item"]) & (check.target == r.target) & (check.method == r.method)]
        official = "; ".join(f"공식 월평균 기준({x.rebase}) {x.confirm_base:.2f}→{x.confirm:.2f}%" for x in c.itertuples())
        notes.append(f"2013~2016년 {u.base:.2f}→{u.cand:.2f}% ({int(u.better_years)}/{int(u.years)}해); {official}")
        if r.primary and r.decision == "BACKTEST_PASSED" and bool(u.confirmed):
            m.loc[i, "decision"] = "INDEPENDENTLY_CONFIRMED"
        if r.primary and r.decision in ("BACKTEST_PASSED",) and r.holm_p is not None and r.holm_p > 0.1:
            m.loc[i, "why"] = "다중 비교 뒤 유의하지 않음"
    m["evidence"] = notes
    hyp = {"mtd": "지나간 날의 가격 합과 남은 날의 추정으로 이번 달 평균을 어림하면 최근 7일 방식보다 낫다", "ma7": "보조: 최근 7일 평균",
           "mix50": "운영 값(월중 갱신 포함)과 일별 모델을 반씩 섞으면 운영 단독보다 낫다", "mix_shrunk": "보조: 지난 오차로 정한 무게를 0.5 쪽으로 당김",
           "mix_h": "보조: 거리마다 미리 정한 무게", "blend": "보조: 일별 모델 단독", "last": "보조: 현재 가격", "season": "보조: 계절만",
           "tri_mix": "운영, 일별 모델, 일별 Chronos-2의 평균", "ai_daily": "보조: 일별 가격에 바로 쓴 Chronos-2", "oper_ai": "보조: 운영과 Chronos-2 반반"}
    for bundle, t in m.groupby("bundle"):
        rows += from_judge(t, bundle, hyp, "도매(5대 도시 중도매 평균의 달 평균)", "2022-2026 갱신한 날", "해마다 1월 1일까지 정답이 나온 2011년 이후")
    rows += from_judge(new, "R3-NEW1", hyp, "도매(달 평균)", "2022-2026 갱신한 날", "Chronos-2는 사전 학습 그대로", feature="일별 도매가 512일")
    summary["monthly"] = m[["bundle", "item", "target", "method", "n", "windows", "confirm_base", "confirm", "relative_gain", "better_years",
                            "floor_mape", "dm_p", "holm_p", "decision", "evidence"]].round(4).to_dict("records")
    summary["new1"] = new[["item", "method", "confirm_base", "confirm", "relative_gain", "decision"]].round(3).to_dict("records")

    # 축산 단기, 상태 전환, 새 가설 2: 기준 둘을 모두 이겨야 한다
    for bundle, t, hypothesis, price, period, feature in (
            ("R3-LS", ls_, "일별 경락가 변화율과 경매 마릿수로 배운 릿지가 현재 가격과 운영 월 예측을 모두 이긴다", "도매시장 경락가", "2025-05~2026-12(한우는 2026-04~)",
             "가격 변화, 이동평균 차이, 계절, 경매 마릿수(+보조 특징)"),
            ("R3-REGIME", reg, "가격 상태(부족·보통·과잉)마다 따로 배운 릿지가 현재 가격과 하나짜리 릿지를 모두 이긴다", "도매(일별)", "2022-2026", "2차 묶음 A 특징"),
            ("R3-NEW2", pork, "돼지 운영 월 예측과 일별 릿지의 평균이 둘 다보다 낫다", "도매시장 경락가", "2025-05~2026-12", "B5와 ridge_heads의 평균")):
        t = t.assign(multi=True)
        final = t.groupby(["item", "target", "method"]).decision.agg(worst)
        if bundle != "R3-REGIME":
            final = final.replace("BACKTEST_PASSED", "INCONCLUSIVE")  # 평가 기간이 두 해가 못 돼 독립 구간이 모자란다
        t["decision"] = [final[(r["item"], r.target, r.method)] for _, r in t.iterrows()]
        rows += from_judge(t, bundle, {"*": hypothesis}, price, period, "2015-01~2019-06 + 달마다 정답이 나온 새 구간" if bundle != "R3-REGIME" else "2011년~",
                           selection=None if bundle != "R3-REGIME" else "2017-2021", feature=feature)
        summary[bundle] = final.reset_index().to_dict("records")
    summary["livestock_table"] = read("livestock_daily_r3.csv").round(2).to_dict("records")
    summary["livestock_reconcile"] = read("livestock_reconcile.csv").groupby(["item", "era"])[["simple_mean_gap_pct", "heads_weighted_gap_pct"]] \
        .agg(lambda x: x.abs().mean()).round(3).reset_index().to_dict("records")

    # 예측 범위
    pi = read("intervals.csv")
    for r in pi.itertuples():
        rows.append(R.row(f"R3-PI-{r.item.upper()}-{r.target}-{r.method}", hypothesis="정답이 나온 지난 오차로 만든 80% 범위가 실제로 77~83%를 담고 폭이 더 좁다",
                          commodity=r.item, price_type="도매(일별)", forecast_horizon=r.target, dataset_version=DATA, algorithm=r.method, baseline="resid_all",
                          selection_period="2018-2021", evaluation_period="2022-2026", sample_count=int(r.n),
                          candidate_metrics={"cover50": r.cover50, "cover80": r.cover80, "cover90": r.cover90, "cover80_min_year": r.cover80_min_year,
                                             "cover80_max_year": r.cover80_max_year, "width80_pct": r.width80, "WIS": r.wis, "pinball": r.pinball,
                                             "cover80_big_move": r.cover80_big_move, "calibration_error": r.calibration_error},
                          relative_improvement=r.wis_vs_ref, leakage_check=LEAK, decision=r.decision,
                          failure_reason=None if r.decision != "REJECTED" else "포함률 77~83%, 해마다 70~90%, WIS 2% 개선 가운데 채우지 못한 것이 있음"))
    summary["intervals"] = pi.groupby("method")[["cover50", "cover80", "cover90", "width80", "wis_vs_ref", "cover80_calm", "cover80_big_move",
                                                 "calibration_error"]].mean().round(2).reset_index().to_dict("records")
    summary["intervals_passed"] = pi[pi.decision.isin(["BACKTEST_PASSED", "EXPERIMENTAL"])][["item", "target", "method", "cover80", "width80", "wis_vs_ref", "decision"]].round(2).to_dict("records")

    # 연말 고정 틀: 탄력성 나눠 쓰기, 양파 되돌림
    y = read("yearahead_r3_judge.csv")
    for r in y.itertuples():
        bundle = "R3-ONION" if r.candidate.startswith("revert") else "R3-POOL"
        rows.append(R.row(f"{bundle}-{r.item.upper()}-{r.candidate}", hypothesis={"partial": "묶음 안 품목의 탄력성을 경험적 베이즈로 나눠 쓴다", "pooled": "보조: 묶음 하나의 탄력성",
                                                                             "revert_thr": "11월 가격이 평년과 문턱 이상 다를 때만 1~6월 예측을 평년 쪽으로 되돌린다",
                                                                             "revert_all": "보조: 문턱 없이 되돌림"}[r.candidate],
                          commodity=r.item, price_type="도매(월평균)", forecast_horizon="1~12개월(매달 예측)", dataset_version=DATA, algorithm=r.candidate,
                          baseline="production", selection_period="2017-2021", evaluation_period="2022-2026",
                          baseline_metrics={"MAPE": r.confirm_base, "select_MAPE": r.select_base, "december": r.december_base},
                          candidate_metrics={"MAPE": r.confirm, "select_MAPE": r.select, "december": r.december, "better_years": r.better_years},
                          improvement_pp=r.confirm_base - r.confirm, relative_improvement=1 - r.confirm / r.confirm_base,
                          confidence_interval={"year_bootstrap_90_pp": [r.gain_low, r.gain_high]}, leakage_check=LEAK, decision=r.decision,
                          failure_reason=None if r.decision != "REJECTED" else "0.3%p·5년 중 4년 기준을 채우지 못함"))
    summary["yearahead"] = y[["item", "candidate", "select_base", "select", "confirm_base", "confirm", "better_years", "decision"]].round(2).to_dict("records")

    # 사과 냉해
    f = json.loads((out / "frost_r3_summary.json").read_text(encoding="utf-8"))
    rows.append(R.row("R3-FROST-APPLE-frost_step", hypothesis="냉해 지수가 그때까지의 상위 1/3을 넘은 해에만 생산을 줄여 잡으면 4·5월에 본 햇사과 예측이 나아진다",
                      commodity="apple", price_type="도매(월평균)", forecast_horizon="햇사과 달(4·5월 가격까지 아는 예측)", dataset_version=DATA,
                      feature_set="산지 관측소 개화기 냉해 지수(orchard_bloom)", algorithm="frost_step", baseline="production", evaluation_period="2019-2026",
                      sample_count=f["years"], independent_period_count=len(f["flagged_years"]),
                      candidate_metrics={"flagged_years": f["flagged_years"], "flagged_better": f["flagged_better"], "production_mae_pp": f["production_mae_pp"]},
                      improvement_pp=f["mean_gain_pp"], confidence_interval={"corr": f["pearson"], "boot95": [f["boot_low95"], f["boot_high95"]],
                                                                             "loo": [f["loo_min"], f["loo_max"]], "without_2020_2023": f["without_2020_2023"],
                                                                             "spearman": f["spearman"]},
                      leakage_check=LEAK, decision=f["decision"], failure_reason="문턱을 넘은 4해 가운데 2해만 나아졌고 평균 오차가 2.2%p 늘었다",
                      next_hypothesis="2027년 5월 초에 지수를 계산해 7월 월보와 견준다(2차 약속 그대로)"))
    summary["frost"] = f

    # 부위별 전이: 공적분이 서지 않으면 오차수정 모형을 쓰지 않는다
    c, prem = read("cuts_r3_judge.csv"), read("cuts_r3_premises.csv").set_index(["source", "part"])
    for r in c.itertuples():
        coint_ok = bool(prem.loc[(r.source, r.part), "coint_p"] < 0.05)
        decision, why = r.decision, None
        if r.method in ("ecm", "nardl", "ecm_stock") and not coint_ok and decision != "REJECTED":
            decision, why = "REJECTED", f"공적분 전제를 채우지 못함(p={prem.loc[(r.source, r.part), 'coint_p']:.2f}). 오차는 줄었지만 이 모형은 쓰지 않는다"
        rows.append(R.row(f"R3-CUT-{r.source}-{r.part}-{r.lead}-{r.method}", hypothesis="돼지 경락가의 변화가 시차를 두고 부위별 가격에 닿는 것을 쓰면 비율 방식보다 낫다",
                          commodity="pork", price_type="부위별 소비자가격(축평원)" if r.source == "consumer" else "부위별 식육포장가격(다봄, 값 미게재)",
                          forecast_horizon=f"{r.part} {r.lead}", dataset_version=DATA, algorithm=r.method, baseline="by_part", evaluation_period="2021-2026",
                          sample_count=int(r.n), baseline_metrics={"MAPE": r.by_part, "flat": r.flat},
                          candidate_metrics={"MAPE": r.candidate_mape, "better_years": r.better_years, "years": r.years, "coint_p": prem.loc[(r.source, r.part), "coint_p"]},
                          improvement_pp=r.by_part - r.candidate_mape, relative_improvement=1 - r.candidate_mape / r.by_part, leakage_check=LEAK,
                          decision=decision, failure_reason=why or (None if decision != "REJECTED" else "0.3%p·해의 4/5·현재 가격보다 나음 가운데 채우지 못한 것이 있음")))
    summary["cuts"] = c.assign(coint_p=[prem.loc[(r.source, r.part), "coint_p"] for r in c.itertuples()]).round(3).to_dict("records")
    summary["cuts_premises"] = prem.reset_index().round(3).to_dict("records")

    # 구매
    v = read("purchase_r3_value.csv")
    for r in v[v.strategy.isin(["oper", "mix50", "agree"])].itertuples():
        rows.append(R.row(f"R3-BUY-{r.item.upper()}-{r.business}-{r.strategy}", hypothesis="예측을 보고 사면 재고 기준 전략과 가격만 보는 전략을 모두 1% 이상 이긴다(가상 사업자)",
                          commodity=r.item, price_type="도매(일별)", forecast_horizon="다음 달 평균", dataset_version=DATA, algorithm=r.strategy, baseline="ss, ma",
                          evaluation_period="2022-2026", independent_period_count=int(r.years),
                          economic_value={"saving_vs_periodic_pct": r.saving_vs_periodic_pct, "saving_vs_ss_pct": r.saving_vs_ss_pct,
                                          "saving_vs_ma_pct": r.saving_vs_ma_pct, "years_beat_both": r.years_beat_both, "business": r.business},
                          leakage_check=LEAK, decision="EXPERIMENTAL" if r.forecast_value else "REJECTED",
                          failure_reason=None if r.forecast_value else "두 기준 전략을 모두 1% 이상, 5년 중 4년 이기지 못함", evidence="실제 거래자료 없음. 수요·창고·비용은 가상 값"))
    summary["purchase"] = v.round(2).to_dict("records")

    # 자료 정제, 출하 속도
    q = json.loads((out / "settlement_dedup_summary.json").read_text(encoding="utf-8"))
    rows.append(R.row("R3-BASE-settlement-dedup", hypothesis="날짜가 겹친 정산정보 파일을 한 번만 세면 2차 256개 판정이 달라지는가", commodity="onion, garlic, apple, pear",
                      dataset_version=DATA, algorithm="dataquality.read", baseline="R2 settlement_formal", sample_count=q["candidates"],
                      candidate_metrics={"decision_changed": q["decision_changed"], "max_abs_mape_change_pp": q["max_abs_mape_change_pp"],
                                         "rows_before_after": q["rows_before_after"]}, decision="BASELINE"))
    rows.append(R.row("R3-STOCK-ONION-ship_pace", hypothesis="가을 가락시장 거래량이 앞선 해보다 많으면 이듬해 1~3월 가격이 덜 오른다(탐색)", commodity="onion",
                      dataset_version=DATA, algorithm="ship_pace", evaluation_period="2021~2025년산", sample_count=5, decision="INCONCLUSIVE",
                      failure_reason="해가 다섯뿐이고 상관이 -0.09다. 가락시장 거래량은 전국 재고가 아니다"))
    n = R.record(rows)
    summary["settlement"] = q
    summary["counts"] = pd.Series([r["decision"] for r in rows]).value_counts().to_dict()
    summary["experiments"] = n
    (out / "r3_summary.json").write_text(json.dumps(R.clean(summary), ensure_ascii=False, indent=1), encoding="utf-8")
    print(n, summary["counts"])
    best = [r for r in rows if r["decision"] in ("INDEPENDENTLY_CONFIRMED", "BACKTEST_PASSED", "SHADOW")]
    for r in best:
        print(r["decision"], r["experiment_id"], r["baseline_metrics"], (r["candidate_metrics"] or {}).get("MAPE"), (r["confidence_interval"] or {}).get("holm_p"))


if __name__ == "__main__":
    main()
