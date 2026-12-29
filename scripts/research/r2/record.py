"""묶음 A~F와 2회차의 결과 csv를 실험 기록(experiments.jsonl)으로 옮긴다. 떨어진 것과 보류한 것도 모두 적는다.

    python scripts/research/r2/record.py --out data/processed/research-r2

같은 실험 번호는 새 결과로 바뀌고, 새로 시험하기 전에 tried()로 같은 조건을 이미 돌렸는지 확인한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from judge import record

LEDGER = Path("docs/research/round2/experiments.jsonl")
PERIOD = "고르기 2017~2021, 확인 2022~2026. 해마다 다시 배우고 정답이 나온 예측만 씀"
WHY = {
    "season": "지난 다섯 해의 같은 때 움직임이 이어진다", "season_half": "지난 다섯 해 움직임의 절반만 이어진다",
    "ridge": "최근 움직임, 평년과의 차이, 등급·지역 차이가 앞날을 말한다(선형)",
    "lgbm": "같은 특징의 비선형 관계를 네 품목이 함께 배운다", "blend": "선형과 나무의 평균이 더 안정적이다",
    "last": "모델 없이 오늘 가격이 운영 예측보다 낫다", "champ_w": "배도 매주 갱신하면 낫다", "mix": "운영 월 예측과 일별 모델은 서로 보완한다",
    "ridge_krei": "월보의 재고·출하·가격 전망이 가격만 본 모델보다 낫다", "krei_price": "월보의 다음 달 가격 전망이 현재 가격보다 낫다",
    "gap": "경락가가 중도매가보다 먼저 움직인다(계수 하나)", "gap_more": "경락가 움직임, 등급 차이, 산지 구성이 더 말한다",
    "best_gap": "경락가 신호가 일별 모델의 남은 오차를 줄인다", "krei_only": "월보 자료만으로도 현재 가격보다 낫다(참고)",
}
NEXT = {"PASS": "Shadow로 새 자료에서 확인", "HOLD": "자료가 늘면 같은 기준으로 다시 채점", "REJECT": "같은 조건으로 되풀이하지 않음",
        "기준": "대조군"}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    return None if isinstance(x, float) and x != x else round(x, 4) if isinstance(x, float) else x


def reason(r) -> str:
    """가격 후보가 떨어진 까닭을 기준 순서대로 적는다."""
    if r.decision == "PASS":
        return ""
    if r.select >= r.select_base:
        return "고르는 기간에 기준보다 나쁨"
    out = []
    if r.relative_gain < 0.05:
        out.append(f"개선 {r.relative_gain * 100:.1f}%로 5%에 못 미침")
    if r.better_years < 4:
        out.append(f"5년 중 {r.better_years}년만 나음")
    if r.gain_high >= 0:
        out.append("90% 구간이 0을 넘음")
    if r.tail_change > 0.05:
        out.append("큰 오차가 커짐")
    if r.decision == "HOLD":
        out.append(f"겹치지 않는 기간이 {r.windows}개뿐(자료 부족)")
    elif not r.challenger:
        out.append("고르는 기간 1등이 아님")
    return ", ".join(out) or "같은 예측 시점에서 묶음 A 후보나 오늘 가격을 못 이김"


def line(eid, version, features, base, r, **more) -> dict:
    row = {"experiment_id": eid, "parent_experiment": None, "hypothesis": WHY.get(getattr(r, "candidate", ""), ""),
           "commodity": getattr(r, "item", None), "forecast_horizon": getattr(r, "target", None), "dataset_version": version,
           "feature_set": features, "model": getattr(r, "candidate", None), "baseline": base, "validation_method": PERIOD,
           "expected_improvement": "상대 5% 이상, 5년 중 4년", "actual_improvement": None, "statistical_uncertainty": None,
           "business_value": None, "leakage_check": "PASS", "decision": getattr(r, "decision", None), "failure_reason": "",
           "next_hypothesis": NEXT.get(getattr(r, "decision", None), "")}
    return clean({**row, **more})


def priced(d: pd.DataFrame, group: str, version: str, features: str, base: str) -> list[dict]:
    return [line(f"R2-{group}-{r.item}-{r.target}-{r.candidate}", version, features, base, r, failure_reason=reason(r),
                 actual_improvement={"baseline_mape": r.confirm_base, "candidate_mape": r.confirm, "relative_pct": r.relative_gain * 100,
                                     "better_years": r.better_years, "select_baseline_mape": r.select_base, "select_mape": r.select},
                 statistical_uncertainty={"gain_90pct_pp": [r.gain_low, r.gain_high], "forecasts": r.n, "windows": r.windows})
            for r in d.itertuples()]


def rows(out: Path) -> list[dict]:
    read = lambda f: pd.read_csv(out / f"{f}.csv")  # noqa: E731
    sha = lambda f: hashlib.sha256((out / f).read_bytes()).hexdigest()[:12]  # noqa: E731
    daily = f"aT 일별 도매가 2010-01~2026-12-22, 예측 파일 {sha('short_term.parquet')}"
    krei = f"{daily}, 월보 추출 {sha('krei_reports.csv')}"
    all_ = priced(read("judge_A"), "A", daily, "일별 가격(움직임, 평년, 등급·도시 차이, 변동성)", "현재 가격 유지")
    all_ += priced(read("judge_B"), "B", krei, "일별 가격 + 월보 재고·출하·가격 전망", "현재 가격 유지")
    c = read("champion")
    c["item"] += c.scope.map({"모든 조사일": "-all", "갱신한 날만": "-fresh"})
    all_ += priced(c, "OP", f"{daily}, 운영 다시 만들기 {sha('next_month.parquet')}", "일별 가격", "운영 월 예측(다음 달)")
    all_ += priced(read("path"), "PATH", daily, "일별 가격", "운영 월 예측(목표 날짜가 든 달, 달 중 갱신 없음)")
    all_ += priced(read("loop2_mix"), "L2", daily, "운영 월 예측 + 일별 모델", "운영 월 예측")

    all_ += [{**r, "validation_method": "고르기 2020~2021, 확인 2022~2026. 2018-07부터 배움", "parent_experiment": "R2-C"}
             for r in priced(read("loop3_auction"), "L3A", f"{daily}, 가락시장 경매 결과 {sha('garak_daily.csv')}", "경락가 신호", "현재 가격 유지")]

    k = read("krei_december")
    for item, g in k[k.year.between(2017, 2026)].dropna(subset=["krei", "actual"]).groupby("item"):
        con = g[g.year >= 2022]
        a, b = con.ape_base.mean(), con.ape_krei.mean()
        y = con.groupby("year")[["ape_base", "ape_krei"]].mean()
        all_.append(clean({"experiment_id": f"R2-B-{item}-december", "parent_experiment": "R1 운영 방식", "commodity": item,
                           "hypothesis": "12월호 재고·출하 전망이 이듬해 저장분 가격 예측을 고친다", "forecast_horizon": "12월 초 고정, 저장분 달",
                           "dataset_version": krei, "feature_set": "운영 예측 + 재고·출하 전년 대비", "model": "ridge 보정", "baseline": "운영 월 예측",
                           "validation_method": PERIOD, "expected_improvement": "0.3%p 이상, 5년 중 4년",
                           "actual_improvement": {"baseline_mape": a, "candidate_mape": b, "better_years": int((y.ape_krei < y.ape_base).sum())},
                           "statistical_uncertainty": "한 해가 독립 표본 하나라 5개", "business_value": None, "leakage_check": "PASS",
                           "decision": "PASS" if b < a - 0.3 else "REJECT", "failure_reason": "운영 예측보다 나빠짐",
                           "next_hypothesis": "실제 저장량 조사를 구해야 다시 볼 만함"}))
    for r in read("settlement_scores").itertuples():
        tested = {c: getattr(r, c) for c in ("last", "M0_price", "M1_auction", "M2_volume", "M3_both", "M4_quality")}
        all_.append(clean({"experiment_id": f"R2-C-{r.item}-{r.target}", "parent_experiment": None, "commodity": r.item,
                           "hypothesis": "가락시장 경락가와 거래량이 도매가보다 먼저 움직인다", "forecast_horizon": r.target,
                           "dataset_version": f"정산정보 2020~2022, {sha('settlement_daily.csv')}", "feature_set": "M0~M4 순차 추가",
                           "model": "ridge", "baseline": "현재 가격 유지", "validation_method": "2020~2021 학습, 2022 채점(탐색, 채택 불가로 미리 정함)",
                           "expected_improvement": "M1~M4가 M0보다 낮음", "actual_improvement": tested,
                           "statistical_uncertainty": f"한 해, 예측 {r.n}개", "business_value": None, "leakage_check": "PASS", "decision": "HOLD",
                           "failure_reason": "자료 부족(3년). 단기 선행 관계는 보이나 현재 가격 유지를 못 이김",
                           "next_hypothesis": "2023~2026년 자료로 on_top 정식 채점"}))
    for r in read("livestock_daily").itertuples():
        all_.append(clean({"experiment_id": f"R2-F-{r.item}-{r.target}", "parent_experiment": None, "commodity": r.item,
                           "hypothesis": "일별 경락가 움직임과 경매두수가 단기 가격을 말한다", "forecast_horizon": r.target,
                           "dataset_version": f"축평원 일별 경락가 {sha('livestock_daily.parquet')}", "feature_set": "일별 가격 + 경매두수",
                           "model": "ridge_heads", "baseline": "현재 가격 유지", "validation_method": f"{r._3}~{r.to} 채점(탐색)",
                           "expected_improvement": "상대 5% 이상", "actual_improvement": {"baseline_mape": r.last, "candidate_mape": r.ridge_heads},
                           "statistical_uncertainty": f"예측 {r.n}개, 확인 기간(2022~2026) 자료가 비어 있음", "business_value": None,
                           "leakage_check": "PASS", "decision": "HOLD", "failure_reason": "자료 부족",
                           "next_hypothesis": "2019-07~2026-12 자료가 들어오면 묶음 A 기준으로 채점"}))
    d = read("judge_D_direction")
    for r in d[d.band.astype(str) == "3"].itertuples():
        why = "" if r.decision == "PASS" else f"Brier 개선 {r.bss * 100:.1f}%, 5년 중 {r.better_years}년" + ("" if r.challenger else ", 고르는 기간 1등이 아님")
        all_.append(line(f"R2-D-{r.item}-d{r.h}-{r.model}", f"방향 예측 {sha('direction.parquet')}", "일별 가격", "같은 달 과거 비율", r,
                         forecast_horizon=f"d{r.h}", model=r.model, hypothesis="오르고 내릴 확률을 과거 비율보다 잘 말한다(±3%)", failure_reason=why,
                         expected_improvement="Brier 5% 이상, 5년 중 4년", statistical_uncertainty={"forecasts": r.n, "ece": r.ece},
                         actual_improvement={"baseline_brier": r.brier_base, "brier": r.brier, "relative_pct": r.bss * 100,
                                             "better_years": r.better_years, "accuracy": r.accuracy}))
    for r in read("judge_D_shock").itertuples():
        all_.append(line(f"R2-D-{r.item}-{r.shock}-{r.model}", f"급등락 예측 {sha('shock.parquet')}", "일별 가격", "같은 달 과거 빈도와 7일 움직임", r,
                         forecast_horizon=r.shock, model=r.model, hypothesis="큰 오름과 내림을 미리 알린다", expected_improvement="PR-AUC가 두 기준보다 높고 4년",
                         failure_reason="" if r.decision == "PASS" else f"PR-AUC {r.pr:.3f}, 기준 {max(r.pr_base, r.pr_momentum):.3f}, {r.better_years}년 나음",
                         actual_improvement={"baseline_pr_auc": max(r.pr_base, r.pr_momentum), "pr_auc": r.pr, "better_years": r.better_years},
                         statistical_uncertainty={"event_spells": r.events_spells}))
    for name, tag in (("judge_E", "E"), ("loop2_purchase", "L3")):
        for r in read(name).itertuples():
            all_.append(line(f"R2-{tag}-{r.item}-{r.business.replace(' ', '')}-{r.strategy}", daily, "방향 확률, 예상 가격, 보관비", "A(매주 같은 양)", r,
                             forecast_horizon="사업자별", model=f"전략 {r.strategy}", hypothesis="예측 신호로 사면 총비용이 준다" + (" (30일 신호)" if tag == "L3" else ""),
                             parent_experiment="R2-D" if tag == "E" else "R2-E", expected_improvement="총비용 1% 이상, 5년 중 4년",
                             actual_improvement={"cost_saving_pct": r.saving * 100, "better_years": r.better_years, "worst_year_pct": r.worst_year * 100},
                             business_value={"saving_won_per_year": r.saving_won_per_year}, statistical_uncertainty="다섯 해",
                             failure_reason="총비용이 1% 이상 꾸준히 줄지 않음" if r.decision == "REJECT" else ""))
    for r in read("loop2_unseen").itertuples():
        ok = r.decision == "확인"
        all_.append(line(f"R2-L1-{r.item}-{r.target}-{r.candidate}", daily, "일별 가격", "현재 가격 유지", r, parent_experiment=f"R2-A-{r.item}-{r.target}-{r.candidate}",
                         hypothesis="통과한 후보가 쓰지 않은 기간에도 낫다", validation_method="2013~2016 채점(학습 자료가 짧아 불리함)", expected_improvement="기준보다 낮고 4년 중 3년",
                         decision="CONFIRMED" if ok else "NOT_CONFIRMED", failure_reason="" if ok else "쓰지 않은 기간에서 개선이 되풀이되지 않음",
                         next_hypothesis="Shadow로 확인", actual_improvement={"baseline_mape": r.base, "candidate_mape": r.mape, "relative_pct": r.relative_gain * 100, "better_years": r.better_years}))
    return all_ + third(read, sha, daily) + fourth(read, sha, daily)


def third(read, sha, daily: str) -> list[dict]:
    """덧붙임 3~5의 묶음(W1~W5, C2)."""
    out = []
    mape = lambda r: {"baseline_mape": r.confirm_base, "candidate_mape": r.confirm, "better_years": r.better_years,  # noqa: E731
                      "select_baseline_mape": r.select_base, "select_mape": r.select}
    for r in read("frost_hourly").itertuples():
        out.append(line(f"R2-W1-{r.item}-{r.candidate}", f"NOAA ISD 시간별 기온, {sha('frost_years.csv')}", f"냉해 지수 {r.candidate}", "운영 월 예측", r,
                        parent_experiment="R3-FROST", forecast_horizon="5월 초·6월 초 예측, 햇과일 8~12월", model="수확량 회귀(원점)",
                        hypothesis="산지 가까운 시간별 기온으로 잰 냉해가 그해 생산 감소를 먼저 말한다", expected_improvement="0.3%p 이상, 5년 중 4년",
                        actual_improvement=mape(r), statistical_uncertainty={"gain_90pct_pp": [r.gain_low, r.gain_high]},
                        failure_reason="평지 관측소에서 한계온도 아래로 내려간 날이 거의 없어 수확량과 관계가 없음",
                        next_hypothesis="과수원 안 관측(농진청 농업기상)으로만 다시 볼 만함"))
    for r in read("frost_orchard").itertuples():
        after = {"orchard_down": "냉해는 생산을 줄이는 쪽으로만 쓴다", "orchard_bloom": "실제 만개일에 맞춘 개화기로 재면 냉해가 더 잘 보인다"}.get(r.candidate)
        out.append(line(f"R2-W1b-{r.item}-{r.candidate}", f"농진청 농업기상 2011~2026, {sha('frost_orchard_years.csv')}", f"산지 냉해 지수 {r.candidate}", "운영 월 예측", r,
                        parent_experiment=f"R2-W1b-{r.item}-orchard_margin" if after else "R2-W1", forecast_horizon="5월 초·6월 초 예측, 햇과일 8~12월",
                        model="수확량 회귀(원점)", hypothesis=after or "산지 안 관측소의 최저기온이 그해 생산 감소를 먼저 말한다",
                        expected_improvement="0.3%p 이상, 5년 중 4년(최고 HOLD)", actual_improvement={**mape(r), "yield_corr": r.corr, "yield_years": r.corr_years},
                        statistical_uncertainty={"gain_90pct_pp": [r.gain_low, r.gain_high]},
                        failure_reason="해마다 고르지 않음" + (". 수확량과는 맞지만 냉해가 온 해가 드묾" if r.item == "apple" else ""),
                        next_hypothesis="2027년 봄 새 자료로 생산 감소 신호를 확인" if r.item == "apple" else NEXT["REJECT"]))
    for r in read("settlement_2023").itertuples():
        tested = {k: v for k, v in zip(["last", "gap", "gap_qty", "qty", "blend", "blend_gap", "blend_gap_qty", "blend_qty"], r[5:])}
        out.append(line(f"R2-C2-{r.item}-{r.target}", f"정산정보 2020~2023, {sha('settlement_2023.csv')}", "경락가 차이, 주간 거래량을 하나씩 더함", "현재 가격 유지", r,
                        parent_experiment=f"R2-C-{r.item}-{r.target}", forecast_horizon=r.target, model="계수 하나씩(on_top)", decision="HOLD",
                        hypothesis="가락시장 거래량이 도매가보다 먼저 움직인다", validation_method="2020~2022 학습, 2023 채점(중간 점검, 판정 안 함)",
                        expected_improvement="거래량을 더하면 오차가 준다", actual_improvement=tested, statistical_uncertainty=f"한 해, 예측 {r.n}개",
                        failure_reason="중간 점검. 거래량을 더해 뚜렷이 나아진 기간이 없음", next_hypothesis="2026년까지 모이면 정식 채점"))
    for n, r in enumerate(read("import_cost").itertuples()):
        out.append(line(f"R2-W2-{r.item}-{n}", f"관세청 수입, FRED 환율, {sha('import_cost.csv')}", r.factor, "운영 월 예측", r,
                        forecast_horizon="1~13개월", model="요인 하나 보정", hypothesis=f"{r.factor}: 원화로 본 수입 원가가 국내 도매가를 움직인다",
                        expected_improvement="0.3%p 이상, 5년 중 4년, 무작위 요인보다 나음",
                        actual_improvement={"select_change_pp": r.select, "confirm_change_pp": r.confirm, "better_years": r.better_years},
                        statistical_uncertainty={"fake_beats": r.fake_beats}, failure_reason="확인 기간에 나아지지 않음"))
    for r in read("cut_lags").itertuples():
        for m in ("lag", "ecm"):
            decision, years = getattr(r, f"{m}_decision"), getattr(r, f"{m}_years")
            out.append(line(f"R2-W3-{r.part}-{m}", f"부위별 식육포장가격 2018-10~2026-11, {sha('cut_lags.csv')}", "경락가 변화의 시차" + (", 평소 간격" if m == "ecm" else ""),
                            "부위별 비율(by_part)", r, commodity="pork", forecast_horizon="2~4개월", model=m, decision=decision,
                            hypothesis="경락가 변화가 다음 달까지 이어서 부위 가격에 닿는다", validation_method="2022~2026 채점, 고르는 기간 없음(최고 HOLD)",
                            expected_improvement="0.3%p 이상, 5년 중 4년, 지금 값 그대로보다 나음",
                            actual_improvement={"baseline_mape": r.by_part, "flat_mape": r.flat, "candidate_mape": getattr(r, m), "better_years": years},
                            statistical_uncertainty=f"예측 {r.n}개(겹침)", next_hypothesis=NEXT[decision],
                            failure_reason="고르는 기간 자료가 없어 채택하지 않음" if decision == "HOLD" else "비율 방식이나 지금 값 그대로보다 꾸준히 낫지 않음"))
    out += [{**r, "validation_method": "고르기 2020~2021, 확인 2022~2024-08(최고 HOLD)"}
            for r in priced(read("apple_grade"), "W4", f"{daily}, 가락시장 후지 2018-07~2024-08", "경락가, 등급 차이, 특 비중", "현재 가격 유지")]
    for r in read("judge_W5").itertuples():
        out.append(line(f"R2-W5-{r.item}-{r.shock}-{r.model}", f"급등락 예측 {sha('shock_relative.parquet')}", "일별 가격", "같은 달 과거 빈도와 7일 움직임", r,
                        parent_experiment="R2-D", forecast_horizon=r.shock, model=r.model, hypothesis="평소 변동의 두 배가 넘는 움직임을 미리 알린다",
                        expected_improvement="PR-AUC가 두 기준보다 높고 4년",
                        failure_reason="" if r.decision == "PASS" else f"PR-AUC {r.pr:.3f}, 기준 {max(r.pr_base, r.pr_momentum):.3f}, {r.better_years}년 나음",
                        actual_improvement={"baseline_pr_auc": max(r.pr_base, r.pr_momentum), "pr_auc": r.pr, "better_years": r.better_years},
                        statistical_uncertainty={"event_spells": r.events_spells}))
    return clean(out)


LIVESTOCK = {"beef": ("2023-04~2026-12 채점, 다달이 다시 배움. 2023~2025년은 처음 보는 해", "네 해 모두"),
             "pork": ("2019-10~2026-12 채점, 다달이 다시 배움. 2019~2024년은 이 방법으로 처음 재는 해", "여덟 해 가운데 일곱 해")}


def fourth(read, sha, daily: str) -> list[dict]:
    """덧붙임 7: 정산정보 정식 시험."""
    d = read("settlement_formal")
    more = d.set_index(["item", "target", "candidate"])
    out = []
    for r in priced(d, "C3", f"{daily}, 정산정보 2020-01~2026-12 {sha('settlement_formal_daily.csv')}", "가락시장 거래량, 경락가, 등급, 크기", "현재 가격 유지"):
        m = more.loc[(r["commodity"], r["forecast_horizon"], r["model"])]
        if m.decision != "REJECT":
            why = ""
        elif m.vs_model <= 0:
            why = f"가격만 쓰는 일별 모델({m.model})보다 {-m.vs_model * 100:.1f}% 나쁨"
        elif m.challenger:
            why = f"개선 {m.relative_gain * 100:.1f}%, 4년 중 {m.better_years}년, 일별 모델 대비 {m.years_vs_model}년"
        else:
            why = "고르는 기간 1등이 아니거나 그 기간에 나아지지 않음"
        r["actual_improvement"].update(daily_model_mape=round(m.model_mape, 4), vs_daily_model_pct=round(m.vs_model * 100, 4))
        fruit = r["commodity"] in ("apple", "pear")
        out.append({**r, "failure_reason": why, "parent_experiment": "R2-W4" if fruit else f"R2-C-{r['commodity']}-{r['forecast_horizon']}",
                    "hypothesis": "상품 공급량과 큰 과일 비중이 도매가보다 먼저 움직인다" if fruit else "가락시장 거래량이 도매가보다 먼저 움직인다",
                    "validation_method": "고르기 2021~2022, 확인 2023~2026. 2020-03부터 배우고 신호는 하루 늦춤",
                    "expected_improvement": "상대 5% 이상, 4년 모두(3년이면 HOLD), 일별 모델보다 나음"})
    pork = read("livestock_formal_pork").assign(file="livestock_formal_pork.parquet")
    f = pd.concat([read("livestock_formal").assign(file="livestock_formal.parquet"), pork])
    for (item, target), g in f.groupby(["item", "target"], sort=False):
        b, r = g.set_index("base"), g.iloc[0]
        out.append(line(f"R2-F2-{item}-{target}-{r.method}", f"축평원 일별 경락가 2015~2026 {sha(r.file)}", "가격 움직임, 계절, 경매 마릿수",
                        "현재 가격, 7일 평균, 운영 월 예측", None, commodity=item, forecast_horizon=target, model=r.method, parent_experiment=f"R2-F-{item}-{target}", decision=r.final,
                        hypothesis="일별 경락가 움직임과 경매두수가 단기 가격을 말한다", validation_method=LIVESTOCK[item][0],
                        expected_improvement=f"기준 셋보다 5%와 0.3%p 이상, {LIVESTOCK[item][1]}", next_hypothesis=NEXT[r.final],
                        actual_improvement={"candidate_mape": r.confirm, "last_mape": b.confirm_base["B0_last"], "ma7_mape": b.confirm_base["B1_ma7"],
                                            "operating_mape": b.confirm_base["B5_oper"], "simple_mape": r.floor_mape, "better_years_vs_last": r.better_years},
                        statistical_uncertainty={"gain_90pct_pp_vs_ma7": [b.ci_low["B1_ma7"], b.ci_high["B1_ma7"]], "forecasts": r.n, "windows": r.windows},
                        failure_reason="" if r.final == "PASS" else "; ".join(f"{k}: {v}" for k, v in b.why.dropna().items() if v)))
    return clean(out)


def tried(path: Path, commodity: str, horizon: str, model: str, features: str) -> list[str]:
    """같은 품목, 기간, 모델, 자료 묶음으로 이미 돌린 실험 번호."""
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [r["experiment_id"] for r in old
            if (r["commodity"], r["forecast_horizon"], r["model"], r["feature_set"]) == (commodity, horizon, model, features)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    new = rows(args.out)
    ids = [r["experiment_id"] for r in new]
    if len(ids) != len(set(ids)):
        raise ValueError("실험 번호가 겹칩니다")
    record(args.ledger, new)
    print(pd.Series([r["decision"] for r in new]).value_counts().to_string(), "\n모두", len(new))


if __name__ == "__main__":
    main()
