"""4차 통합 보고서를 만든다. 글은 아래 TEXT에 있고 표는 모두 결과 csv에서 계산한다.

    python scripts/research/r4/report4.py --results data/processed/research-r4

`[[이름]]` 자리에 tables()의 표가 들어간다. 이름이 맞지 않으면 멈춘다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import bundle4 as B  # noqa: E402

ORDER = ["onion", "bulb", "clove", "apple", "pear", "beef", "pork"]
CROPS = ["onion", "garlic", "apple", "pear"]
AIM = {"onion": 18, "bulb": 9, "clove": 7.5, "apple": 13, "pear": 11, "beef": 5.5, "pork": 6.3}
FAR = {"onion": 15, "bulb": 7, "clove": 6, "apple": 10, "pear": 9, "beef": 5, "pork": 5.5}
# 3차 보고서 20절(축산 일별)에서 그대로 옮긴 값. 4차에는 새 일별 자료가 없어 다시 채점하지 않았다.
LIVESTOCK = {"beef": {"d1": 1.60, "d3": 1.82, "d7": 1.93, "d14": 2.85, "d30": 3.64}, "pork": {"d1": 2.06, "d3": 2.76, "d7": 2.99, "d14": 4.31, "d30": 6.14}}
STATE = ["BACKTEST_PASSED", "HISTORICALLY_RECHECKED", "INCONCLUSIVE", "EXPERIMENTAL", "REJECTED"]
f2 = lambda v: "-" if v is None or pd.isna(v) else f"{v:.2f}"  # noqa: E731


def md(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def gain(base: float, new: float) -> list[str]:
    return [f"{base - new:+.2f}", f"{100 * (base - new) / base:+.1f}%"]


def tables(results: Path) -> dict[str, str]:
    csv = lambda n: pd.read_csv(results / f"{n}.csv")  # noqa: E731
    out: dict[str, str] = {}
    year, passed, horizon = csv("yearahead_summary").set_index("series"), csv("passed"), csv("horizons")
    steps = B.steps(results).pivot(index="item", columns="step", values="mape")
    short = csv("short_judge")

    # 요약과 비교
    out["연말"] = md(["품목", "R1", "R2", "R3", "R4", "개선폭", "상대 개선율", "채택 상태"],
                     [[B.KO[s], *[f2(year.oper[s])] * 4, "0.00", "0.0%", "운영 그대로. 주 후보 REJECTED"] for s in ORDER])
    out["목표"] = md(["품목", "운영 오차", "4차 목표", "장기 목표", "목표까지", "4차 주 후보(resid_panel)", "현재 가격 유지", "평년", "지난해 같은 달"],
                     [[B.KO[s], f2(year.oper[s]), AIM[s], FAR[s], f"{year.oper[s] - AIM[s]:.2f}%p 모자람", *(f2(year.loc[s, c]) for c in ("resid_panel", "last", "normal", "last_year"))] for s in ORDER])
    verdict = {"onion": "BACKTEST_PASSED(강함)", "garlic": "REJECTED(3차 방식보다 0.07%p만 나음)", "apple": "REJECTED(3차 방식보다 나은 해 3/5)", "pear": "HISTORICALLY_RECHECKED(중간)"}
    out["이번 달"] = md(["품목", "R1", "R2", "R3", "R4", "개선폭", "상대 개선율", "채택 상태"],
                       [[B.KO[i], *[f2(steps.loc[i, "운영 값"])] * 2, f2(steps.loc[i, "본 날 + 7일 평균"]), f2(steps.loc[i, "본 날 + 릿지"]),
                         *gain(steps.loc[i, "운영 값"], steps.loc[i, "본 날 + 릿지"]), verdict[i]] for i in CROPS])
    s = short[(short.method == "stack") & (short.target == "next_calendar_month")]
    s = s[s.scope == "refresh"] if "scope" in s else s
    oper, last = (s[s.base == b].set_index("item") for b in ("oper", "last"))
    verdict = {"onion": "BACKTEST_PASSED(약함)", "garlic": "REJECTED", "apple": "INCONCLUSIVE(표본 부족)", "pear": "REJECTED(나은 해 3/5)"}
    r3 = {"onion": "8.61*"}
    out["다음 달"] = md(["품목", "R1", "R2", "R3", "R4", "개선폭", "상대 개선율", "채택 상태", "현재 가격 유지", "현재 가격 대비 상대 개선"],
                       [[B.KO[i], *[f2(oper.confirm_base[i])] * 2, r3.get(i, "통과 없음"), f2(oper.confirm[i]), *gain(oper.confirm_base[i], oper.confirm[i]), verdict[i],
                         f2(last.confirm_base[i]), gain(last.confirm_base[i], last.confirm[i])[1]] for i in CROPS])
    out["통과"] = md(["품목", "대상", "후보", "비교 기준", "기준 오차", "후보 오차", "Holm p", "판정", "근거의 강도"],
                    [[B.KO[r.item], B.GOAL[r.target], r.method, {"oper": "운영", "mtd7": "3차 방식", "last": "현재 가격"}[r.base], f2(r.base_mape), f2(r.mape), f2(r.holm_p), r.decision, r.strength]
                     for r in passed.itertuples(index=False)])

    # 거리별
    h = horizon.set_index(["series", "horizon"])
    keys = ["d1", "d3", "d7", "d14", "d30", "next_calendar_month", "month_3", "month_6", "month_12"]
    head = ["품목", "1일", "3일", "7일", "14일", "30일", "다음 달", "3개월", "6개월", "12개월"]
    cell = lambda s, k, c: f2(h.loc[(s, k), c]) if (s, k) in h.index else (f2(LIVESTOCK[s][k]) + "†" if s in LIVESTOCK and k in LIVESTOCK[s] else "자료 없음")  # noqa: E731
    out["거리"] = md(head, [[B.KO[s], *(cell(s, k, "current") for k in keys)] for s in ORDER])
    out["거리 후보"] = md(head, [[B.KO[s], *(f2(h.loc[(s, k), "r4"]) if (s, k) in h.index else "-" for k in keys)] for s in ORDER])
    names = {"next_calendar_month": "다음 달", "month_3": "3개월", "month_6": "6개월", "month_12": "12개월", **{k: v for k, v in B.GOAL.items() if k in ("d1", "d3", "d7", "d14", "d30", "avg7", "avg30")}}
    out["평균 목표"] = md(["품목", "대상", "건수", "현재 가격", "stack", "상대 개선율", "중앙값 오차", "90% 분위 오차", "가장 큰 10%의 평균", "RMSE(원)", "WAPE", "치우침"],
                      [[B.KO[r.series], names[r.horizon], r.n, f2(r.current), f2(r.r4), gain(r.current, r.r4)[1], f2(r.median_ape), f2(r.p90_ape), f2(r.top10_mape), f"{r.rmse:.0f}", f2(r.wape), f"{r.bias_pct:+.2f}"]
                       for r in horizon[horizon.r4_method == "stack"].itertuples(index=False)])

    # 모델과 목표 변수
    n = short[(short.target == "next_calendar_month") & (short.base == "oper")]
    n = (n[n.scope == "refresh"] if "scope" in n else n).drop_duplicates(["item", "method"])
    wide = n.pivot(index="method", columns="item", values="confirm")
    label = {"stack": "stack(주 후보)", "equal": "같은 무게 평균", "ridge": "릿지", "lgbm": "LightGBM", "season_half": "계절 절반", "last": "현재 가격", "midas": "MIDAS", "umidas": "U-MIDAS",
             "city_ridge": "도시 특징 릿지"}
    label |= {m: f"목표 {m.removeprefix('ridge_')}" for m in wide.index if re.match(r"(ridge_)?[A-E]_", m)}
    rows = [["운영", *(f2(oper.confirm_base[i]) for i in CROPS)]] + [[label[m], *(f2(wide.loc[m, i]) for i in CROPS)] for m in label if m in wide.index]
    out["단기 모델"] = md(["방법", *(B.KO[i] for i in CROPS)], rows)
    out["모델 연간"] = md(["품목", "운영", "함께 배운 월 모델", "FM 섞기", "Chronos-2", "TimesFM 2.5", "Toto 2.0", "저장 비용"],
                       [[B.KO[s], *(f2(year.loc[s, c]) for c in ("oper", "resid_panel", "fm_mix", "chronos2", "timesfm25", "toto2", "carry"))] for s in ORDER])
    mj = csv("monthly_judge").drop_duplicates(["series", "method"]).set_index(["method", "series"])
    pick = [m for m in mj.index.get_level_values(0).unique() if re.match(r"(ridge|lgbm)_[A-E]_|resid_", m)]
    out["월 목표 변수"] = md(["방법", *(B.KO[s] for s in ORDER)], [["운영", *(f2(mj.loc[(pick[0], s), "confirm_base"]) for s in ORDER)]] +
                        [[f"`{m}`", *(f2(mj.loc[(m, s), "confirm"]) if (m, s) in mj.index else "-" for s in ORDER)] for m in pick])

    # 이번 달
    ph = csv("now_phase")
    out["월초"] = md(["품목", "예측한 날", "건수", "운영", "3차 방식", "본 날 + 최근 가격", "4차 릿지", "남은 날: 최근 가격", "남은 날: 7일 평균", "남은 날: 릿지"],
                    [[B.KO[r["item"]], r["part"], r["n"], *(f2(r[c]) for c in ("oper", "mtd7", "m_last", "now_ridge", "rest_last", "rest_ma7", "rest_ridge"))] for _, r in ph.iterrows()])
    order = ["운영 값", "본 날 + 운영 값", "본 날 + 7일 평균", "본 날 + 최근 가격", "본 날 + 릿지"]
    out["단계"] = md(["품목", *order], [[B.KO[i], *(f2(steps.loc[i, c]) for c in order)] for i in CROPS])
    rest = csv("now_rest_judge")
    rest = rest[(rest.scope == "refresh") & (rest.base == "r_last")].pivot(index="method", columns="item", values="confirm")
    out["남은 날"] = md(["남은 날 예측", *(B.KO[i] for i in CROPS)], [[f"`{m}`", *(f2(rest.loc[m, i]) for i in CROPS)] for m in rest.index])

    # 이탈, 생산, 상한
    d = csv("deviation_judge").query("method == 'gate'")
    out["이탈"] = md(["품목", "기간", "건수", "계절이 틀린 수", "고친 수", "정밀도", "재현율", "망친 비율", "방향 적중(계절)", "방향 적중(후보)", "Brier 개선율(BSS)", "Brier 개선 90% 구간", "AUC", "가격 오차", "운영 오차"],
                    [[B.KO[r.series], r.period, r.n, r.season_wrong, r.fired, *(f2(v) for v in (r.precision, r.recall, r.spoiled_share, r.hit_rule, r.hit, r.bss)), f"{r.brier_gain_low:+.3f}~{r.brier_gain_high:+.3f}", f2(r.auc), f2(r.mape), f2(r.mape_oper)]
                     for r in d.itertuples(index=False)])
    v = csv("revision_judge")
    v = v[v.scope == v.scope.iloc[0]]
    what = {"rev_prod": "가장 새 월보 생산 전망", "rev_ridge": "수정률로 배운 릿지", "perfect": "실제 생산량을 미리 앎"}
    out["생산"] = md(["품목", "방법", "건수", "운영 17~21", "후보 17~21", "운영 22~26", "후보 22~26", "나은 해", "판정"],
                    [[B.KO[r.series], what.get(r.method, r.method), r.n, *(f2(x) for x in (r.select_base, r.select, r.confirm_base, r.confirm)), f"{r.better_years}/{r.years}", r.decision] for r in v.itertuples(index=False)])
    out["상한"] = md(["품목", "넣은 정보", "건수", "운영", "넣은 뒤", "나은 해"], [[B.KO[r.series], r.information, r.n, f2(r.confirm_base), f2(r.confirm), f"{r.better_years}/5"] for r in csv("oracle").itertuples(index=False)])
    out["위험"] = md(["기간", "건수", "크게 틀린 비율", "정밀도", "재현율", "AUC"], [[r.period, r.n, *(f2(x) for x in (r.big_share, r.precision, r.recall, r.auc))] for r in csv("risk").query("series == 'all'").itertuples(index=False)])

    # 큰 움직임, 범위, 방향
    out["급변"] = md(["품목", "대상", "실제 움직임", "건수", "목표 달 수", "현재 가격", "stack", "상대 개선율"],
                    [[B.KO[r.item], B.GOAL[r.target], r.state, r.n, r.goal_months, f2(r.base), f2(r.stack), gain(r.base, r.stack)[1]] for r in csv("surges").itertuples(index=False)])
    u = csv("uncertainty")
    u = u[(u.interval == "empirical") & (u.period == "2022~2026") & u.method.isin(["stack", "now_ridge"]) & u.target.isin(["current_month", "next_calendar_month", "d7", "d30", "avg30"])]
    out["범위"] = md(["품목", "대상", "모델", "건수", "80% 범위에 든 비율", "범위 폭(%)", "방향 적중", "계절 규칙 적중", "BSS", "Brier 개선 90% 구간"],
                    [[B.KO[r.item], B.GOAL[r.target], r.method, r.n, *(f2(x) for x in (r.coverage80, r.width_pct, r.hit, r.season_hit, r.bss)), f"{r.brier_gain_low:+.3f}~{r.brier_gain_high:+.3f}"] for r in u.itertuples(index=False)])
    big = csv("large_errors")
    big = big[big.forecast == "12월 초 고정"].groupby("series", sort=False).head(3)
    out["큰 오차"] = md(["품목", "자료 마감", "목표 달", "실제(원/kg)", "운영", "4차 주 후보", "운영 오차", "후보 오차"],
                      [[B.KO[r.series], r.origin, r.goal, f"{r.actual:,.0f}", f"{r.oper:,.0f}", f"{r.candidate:,.0f}", f"{r.oper_ape:.1f}", f"{r.candidate_ape:.1f}"] for s in ORDER for r in big[big.series == s].itertuples(index=False)])

    # 해마다
    m = B.month_frame(pd.read_parquet(results / "monthly4.parquet"))
    m = m[m.december & (m.year == pd.PeriodIndex(m.cut, freq="M").year + 1) & (m.year >= 2017)]
    m = m.assign(ape=100 * np.abs(np.expm1(m.oper - m.actual))).dropna(subset=["ape"])
    by = m.pivot_table(index="year", columns="series", values="ape")
    out["해마다"] = md(["목표 해", *(B.KO[s] for s in ORDER)], [[y, *(f2(by.loc[y, s]) for s in ORDER)] for y in by.index])
    out["현실 범위"] = md(["품목", "가운데 해들의 오차(해별 25~75%)", "가장 좋은 해", "가장 나쁜 해", "2017~2021", "2022~2026"],
                       [[B.KO[s], f"{by[s].quantile(.25):.1f}~{by[s].quantile(.75):.1f}", f"{by[s].min():.1f}", f"{by[s].max():.1f}({by[s].idxmax()})", f2(year.oper_2017_2021[s]), f2(year.oper_2022_2026[s])] for s in ORDER])

    # 기록
    ledger = [json.loads(x) for x in (B.DOCS / "experiments_r4.jsonl").read_text(encoding="utf-8").splitlines()]
    count = Counter((x["experiment_id"].split("-")[1], x["decision"]) for x in ledger)
    groups = {x["experiment_id"].split("-")[1]: x["hypothesis"] for x in ledger}
    out["장부"] = md(["묶음", "가설", *STATE, "합"], [[g, t, *(count[g, s] for s in STATE), sum(count[g, s] for s in STATE)] for g, t in groups.items()] +
                    [["합", "", *(sum(count[g, s] for g in groups) for s in STATE), len(ledger)]])
    rob = csv("robustness")
    keep = {(r.item, r.target, r.method, r.base) for r in passed.itertuples(index=False)}
    rob = rob[[(r.item, r.target, r.method, r.base) in keep or (r.base in ("m_last", "equal") and (r.item, r.target) in {(a, b) for a, b, *_ in keep}) for r in rob.itertuples(index=False)]]
    ko = {"oper": "운영", "mtd7": "3차 방식", "last": "현재 가격", "m_last": "본 날 + 최근 가격", "equal": "같은 무게 평균"}
    ok = {True: "예", False: "아니오"}
    out["강건성"] = md(["품목", "대상", "기준", "목표 달 수", "개선(%p)", "구간 위 끝", "가장 좋은 한 해를 뺀 개선", "그때 기준 충족", "다른 날짜 집합에서 충족"],
                     [[B.KO[r.item], B.GOAL[r.target], ko[r.base], r.goal_months, f2(r.gain_pp), f"{r.ci_high:+.2f}", f2(r.drop_best_gain_pp), ok[r.drop_best_ok], ok[r.other_ok]] for r in rob.itertuples(index=False)])
    live = pd.DataFrame([json.loads(x) for x in (B.DOCS / "live/forecasts.jsonl").read_text(encoding="utf-8").splitlines()])
    near = live[live.target.isin(["current_month", "next_calendar_month"])]
    out["실전"] = md(["품목", "대상", "모델", "예측(원/kg)", "80% 범위", "정답 공개 예정"],
                    [[r.commodity_name, B.GOAL[r.target], r.model_name, f"{r.predicted_price:,.0f}", "-" if pd.isna(r.predicted_p10) else f"{r.predicted_p10:,.0f}~{r.predicted_p90:,.0f}", r.actual_available_at] for r in near.itertuples(index=False)])
    inv = pd.read_csv(B.DOCS / "data_inventory.csv", dtype=str).fillna("-")
    out["자료"] = md(list(inv.columns), inv.values.tolist())
    feat = pd.read_csv(B.DOCS / "feature_registry.csv", dtype=str).fillna("-")
    out["특징"] = md(list(feat.columns), feat.values.tolist())
    w = csv("short_weights")
    w = w[(w.target == "next_calendar_month") & (w.year == 2026)]
    out["무게"] = md(["품목", "운영", "현재 가격", "릿지", "LightGBM", "계절 절반"], [[B.KO[r["item"]], *(f"{r[c]:.3f}" for c in ("oper", "last", "ridge", "lgbm", "season_half"))] for _, r in w.iterrows()])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    made = tables(args.results)
    text = Path(__file__).with_name("report4_text.md").read_text(encoding="utf-8")
    used = set(re.findall(r"\[\[(.+?)\]\]", text))
    if used != set(made):
        raise SystemExit(f"글에만 있음: {sorted(used - set(made))}, 표에만 있음: {sorted(set(made) - used)}")
    out = B.DOCS / "FARMPRICE_R4_COMPREHENSIVE_REPORT.md"
    out.write_text(re.sub(r"\[\[(.+?)\]\]", lambda m: made[m[1]], text), encoding="utf-8")
    print(f"{out} {len(out.read_text(encoding='utf-8')):,}자")


if __name__ == "__main__":
    main()
