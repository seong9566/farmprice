"""9차 보고서: report_template.md, support_template.md의 {{이름}}에 결과 파일의 표와 숫자를 채운다. 숫자를 손으로 옮기지 않는다.

    python scripts/research/r9/write9.py --work out/r9 --r8 out/r8    # docs/research/round9/FARMPRICE_R9_COMPREHENSIVE_REPORT.md, FARMPRICE_R9_SUPPORT_DOCS.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8")]
from series8 import ITEM32

DOCS = HERE.parents[2] / "docs/research/round9"
R8_NM = {"양파": (11.61, None, 9.16, 11.17, 9.38, 9.45, 9.44, 9.99), "깐마늘": (3.10, None, 2.41, 2.93, 2.51, 2.44, 2.44, 2.69), "사과": (10.74, None, 7.75, 8.45, 8.13, 10.12, 10.09, 9.99),
         "배": (10.95, None, 8.52, 9.10, 8.46, 8.92, 8.83, 8.95), "한우": (3.92, 2.54, None, 3.10, 2.85, 3.12, 2.62, 2.81), "돼지": (5.38, None, None, 5.05, 4.65, 4.64, 4.65, 4.39)}  # 8차 보고서 2절의 표
EN = {"양파": "onion", "깐마늘": "clove", "사과": "apple", "배": "pear", "한우": "beef", "돼지": "pork"}
NEED = {"fruitveg": "하우스 작황과 앞으로 2~4주 출하 예정(산지 농협), 중기 기상 예보", "leaf": "정식 면적과 산지 포전 상태, 열흘 단위 출하 예정, 기상 예보", "fruit": "저장고별 재고와 출고 계획, 품종별 출하 의향", "spice": "저장 재고와 월별 출고, 수입 계약 물량",
        "grain": "저장 재고와 출고, 산지 가격", "live": "도축 예약 마릿수, 출하 체중, 질병 이동 제한"}


def num(x, d: int = 2) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def md(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def page(t: pd.DataFrame) -> str:
    rows = [[r["품목"], r["예측 기간"], num(r["R1~R8 최고 MAPE"]), num(r["R9 MAPE"]), num(r["R1~R8 최고 MAPE"] - r["R9 MAPE"]), num(r["상대 개선율(%)"], 1), f"{r['목표 MAPE']:.2f}".removesuffix("0"), r["목표 달성 여부"], r["근거의 신뢰 수준"], 0, r["최종 권장 모델"]] for _, r in t.iterrows()]
    return md(["품목", "예측 기간", "R1~R8 최고 MAPE", "R9 MAPE", "절대 개선폭(%p)", "상대 개선율(%)", "목표 MAPE", "목표 달성 여부", "근거의 신뢰 수준", "실전 채점 건수", "최종 권장 모델"], rows)


def cell(v, d=1) -> str:
    return num(v, d)


def facts(w: Path, r8: Path) -> dict[str, str]:
    rd = lambda n, **k: pd.read_csv(w / n, **k)
    ko = pd.read_csv(r8 / "series_meta.csv").set_index("key").ko.to_dict() | {v: k for k, v in ITEM32.items()}
    old, new, va = rd("tables/existing.csv"), rd("tables/new.csv"), rd("tables/varieties.csv")
    pool, dev, ho = rd("head_pool.csv"), rd("dev_pool.csv"), rd("head_old.csv")
    out: dict[str, str] = {"FIRST_OLD": page(old), "FIRST_NEW": page(new)}
    # ---- 목표와 판정 세기
    for n, t in (("OLD", old), ("NEW", new)):
        out |= {f"{n}_CELLS": str(len(t)), f"{n}_HIT": str((t["목표 달성 여부"] == "R9 달성").sum()), f"{n}_PRIOR": str((t["기존 모델의 목표 달성"] == "달성").sum())}
        hit = t[t["목표 달성 여부"] == "R9 달성"]
        out[f"{n}_HITLIST"] = ", ".join(f"{r['품목']} {r['예측 기간']} {num(r['R9 MAPE'])}%(목표 {num(r['목표 MAPE'])}%)" for _, r in hit.iterrows()) or "없음"
        out[f"{n}_BETTER"], out[f"{n}_WITH"] = str((t["상대 개선율(%)"] > 0).sum()), str(t["R9 MAPE"].notna().sum())
    given = new[new["목표의 뜻"] == "지시문 숫자"]
    out["GIVEN_CELLS"], out["GIVEN_HIT"] = str(len(given)), str((given["목표 달성 여부"] == "R9 달성").sum())
    good = pd.concat([old, new])
    good = good[good["근거의 신뢰 수준"].isin(["강함(백테스트)", "보통(백테스트)"])]
    out["GOOD"] = md(["품목", "예측 기간", "1~8차 최고", "9차", "상대 개선율(%)", "90% 구간(%p)", "이긴 해", "Holm p"], [[r["품목"], r["예측 기간"], num(r["R1~R8 최고 MAPE"]), num(r["R9 MAPE"]), num(r["상대 개선율(%)"], 1), r["90% 구간"], r["이긴 해"], num(r["Holm p"])] for _, r in good.iterrows()])
    out["GOOD_N"] = str(len(good))
    uniq = pool[~pool.key.isin(["cherry_daechu", "apple_rep", "pear_rep"]) & pool["view"].isin(["all", "d23"])]
    out |= {"POOL_N": str(len(uniq)), "POOL_OK": str((uniq.decision == "CONFIRMED").sum()), "POOL_BAD": str((uniq.ci_low > 0).sum()), "POOL_CHANCE": f"{len(uniq) * 0.05:.0f}"}
    f = rd("fair9.csv")
    f = f[f["view"].isin(["all", "d23"]) & ~f.key.isin(["cherry_daechu"])]
    rows = []
    for t, v, label in (("D7", "all", "7일 뒤"), ("D30", "all", "30일 뒤"), ("NM", "d23", "다음 달(23일 기준)"), ("M2", "d23", "2개월 뒤(23일 기준)"), ("M3", "all", "3개월 뒤"), ("M6", "all", "6개월 뒤")):
        q = f[(f.target == t) & (f["view"] == v)]
        g = lambda c, q=q: (np.exp(np.log(q.r9_mape / q[c]).mean()) - 1) * 100
        win = (q.r9_mape < q.picked_mape).mean() * 100
        rows.append([label, len(q), *[f"{g(c):+.1f}%" if q[c].notna().any() else "없음" for c in ("g8_mape", "krid_mape", "simple_mape", "picked_mape", "best_mape")], f"{win:.0f}%"])
        for c, n in (("g8_mape", "G8"), ("picked_mape", "PICK"), ("best_mape", "BEST")):
            out[f"{n}_{t}"] = f"{abs(g(c)):.1f}"
    out["FAIR"] = md(["예측 기간", "줄 수", "8차 전역 모델 하나", "품목별 릿지", "가장 나은 단순 규칙", "미리 고른 1~8차 최고(사후 비교)", "정답을 본 뒤 고른 1~8차 최고", "미리 고른 최고를 이긴 줄"], rows)
    # ---- 차수별
    nm = ho[(ho.target == "NM") & (ho["view"] == "all")].set_index(["item", "cand"]).r9_mape
    n23 = ho[(ho.target == "NM") & (ho["view"] == "d23") & (ho.cand == "r9b")].set_index("item")
    out["ROUNDS"] = md(["품목", "운영(1차)", "2차", "4차", "5차", "6차", "7차", "1~7차 최고", "8차", "**9차**", "23일 기준: 최고 → 9차"], [[k, *[num(x) for x in v], num(nm[(EN[k], "r9b")]), f"{num(n23.best_mape[EN[k]])} → {num(n23.r9_mape[EN[k]])}"] for k, v in R8_NM.items()])
    views = [("first", "월초"), ("d5", "5일"), ("d10", "10일"), ("d15", "15일"), ("d20", "20일"), ("d23", "**23일**"), ("d25", "25일"), ("eom", "말일"), ("all", "전체")]
    o = ho[(ho.target == "NM") & (ho.cand == "r9b")].set_index(["item", "view"]).r9_mape
    m = pool[pool.target == "NM"].set_index(["key", "view"]).r9_mape
    d = pd.read_parquet(w / "old9_pred.parquet")
    d = d[(d.target == "NM") & (d.on <= 5)].sort_values("on").groupby(["item", "block"]).head(1)
    first = ((np.exp(d.r9b.astype(float) - d.actual.astype(float)) - 1).abs() * 100).groupby(d["item"]).mean()
    rows = [[k, num(first.get(e), 1), *[num(o.get((e, v), np.nan), 1) for v, _ in views[1:]]] for k, e in EN.items()]
    rows += [[k, *[num(m.get((e, v), np.nan), 1) for v, _ in views]] for k, e in ITEM32.items() if k not in (*EN, "통마늘") and (e, "all") in m.index]
    out["DAYS"] = md(["품목", *[b for _, b in views]], rows)
    hz = ("D1", "D3", "D7", "D14", "D30", "A7", "A30", "CM", "NM", "M2", "M3", "M6", "M12")
    h = pool[pool["view"] == "all"].set_index(["key", "target"]).r9_mape
    out["HORIZON"] = md(["품목", "1일 뒤", "3일", "7일", "14일", "30일", "앞 7일 평균", "앞 30일 평균", "이번 달", "다음 달", "2개월 뒤", "3개월", "6개월", "12개월"], [[k, *[num(h.get((e_, t), np.nan), 1) for t in hz]] for k, e in ITEM32.items() for e_ in ["bulb_daeseo" if k == "통마늘" else e] if (e_, "D7") in h.index])
    q = pool[(pool.target == "NM") & (pool["view"] == "d23")].set_index("key")
    out["METRIC"] = md(["품목", "MAPE", "중앙값", "WAPE", "MAE(원)", "RMSE(원)", "상위 10% 오차", "방향 적중(%)"], [[k, *[num(q.loc[e, c], 1) for c in ("r9_mape", "median_ape", "wape")], *[f"{q.loc[e, c]:,.0f}" for c in ("mae", "rmse")], num(q.loc[e, "top10"], 1), num(q.loc[e, "direction_hit"], 0)] for k, e in ITEM32.items() if e in q.index])
    # ---- 품종
    v = va[~va["품종"].str.contains("대표")]
    lab = {"CONFIRMED": "확인", "BETTER": "낫지만 불확실", "TIE": "같음", "WORSE": "나쁨"}
    rows = []
    for name, q in v.groupby("품종", sort=False):
        q = q.set_index("target")
        rows.append([name, *[f"{num(q.loc[t].best_mape, 1)} → {num(q.loc[t].r9_mape, 1)} {lab[q.loc[t].decision]}" if t in q.index else "표본 부족" for t in ("D7", "D30", "NM", "M3")]])
    out["VAR"] = md(["품종·작형", "7일 뒤", "30일 뒤", "다음 달(23일)", "3개월 뒤"], rows)
    s = rd("head_trans_service.csv")
    nm_ = {"apple_rep": "사과(그날 거래 품종)", "pear_rep": "배(그날 거래 품종)", "baechu": "배추", "radish": "무", "citrus": "감귤", "grape": "포도", "cherry": "방울토마토"}
    out["TRANS"] = md(["대표 줄", "몇 달 뒤", "표본", "일수", "8차", "9차", "9차 + 전환 처리", "8차 대비(%)", "90% 구간(%p)"], [[nm_[r.key], r.k, r["sample"], int(r.n), num(r.g8, 1), num(r.r9, 1), num(r.r9t, 1), f"{r.gain_vs_g8_pct:+.1f}", f"{r.ci_low:+.1f}~{r.ci_high:+.1f}"] for _, r in s[s.key.isin(["apple_rep", "pear_rep", "baechu", "radish", "citrus", "grape"]) & (s.k.isin([1, 3]))].iterrows()])
    # ---- 장기
    p = pool[(pool["view"] == "all") & pool.target.isin(["M2", "M3", "M6", "M12"]) & pool.key.isin(ITEM32.values())]
    piv = p.pivot_table(index="key", columns="target", values=["best_mape", "r9_mape"])
    rows = [[k, *[f"{num(piv.loc[e, ('best_mape', t)], 1)} → {num(piv.loc[e, ('r9_mape', t)], 1)}" for t in ("M2", "M3", "M6", "M12")]] for k, e in ITEM32.items() if e in piv.index]
    out["LONG"] = md(["품목", "2개월 뒤", "3개월 뒤", "6개월 뒤", "12개월 뒤"], rows)
    q = p[p.target == "M2"].sort_values("gain_pct", ascending=False)
    out["M2_OK"] = ", ".join(f"{ko[r.key]} {num(r.best_mape)}→{num(r.r9_mape)}%" for r in q[q.decision == "CONFIRMED"].itertuples())
    out["M2_OK"] = f"뚜렷한 곳은 {out['M2_OK']}입니다" if out["M2_OK"] else "뚜렷하게 나아진 곳은 없습니다"
    z = pool[(pool.target == "M12") & (pool["view"] == "all")]
    out |= {"M12_N": str(len(z)), "M12_BAD": str((z.decision == "WORSE").sum()), "M2_BEST": f"{-(np.exp(np.log(f[(f.target == 'M2') & (f['view'] == 'd23')].eval('r9_mape / best_mape')).mean()) - 1) * 100:.0f}"}
    # ---- 새 자료
    a = rd("head_ablation.csv")
    G = {"auction": "가락 경매가(조사가보다 먼저 나오는 값)", "outlook": "농업관측 월보 전망", "volume": "가락 반입 물량과 정산가", "arrive": "반입 물량 예측", "fm": "시계열 AI(Chronos-2)"}
    rows = []
    for g, name in G.items():
        q = a[(a.group == g) & (a.key != "cherry_daechu")]
        r = []
        for t in ("D7", "D30", "NM", "M3"):
            z = q[q.target == t]
            r.append(f"{(z['with'] / z.without).pipe(np.log).mean() * 100:+.1f}% ({int((z.ci_high < 0).sum())}/{int((z.ci_low > 0).sum())})")
        best = q[q.ci_high < 0].assign(r=lambda d: d.diff_pp / d.without * 100).sort_values("r").head(3)
        rows.append([name, *r, ", ".join(f"{ko.get(b.key, b.key)} {SHORT[b.target]} {b.without:.1f}→{b.without + b.diff_pp:.1f}" for b in best.itertuples()) or "없음"])
    out["ABL"] = md(["자료 묶음", "7일", "30일", "다음 달", "3개월", "가장 도움 된 곳(뺀 값→넣은 값, 보정 전)"], rows)
    # ---- 공급
    s = rd("arrive_scores.csv").groupby("target")[["recent", "last_year", "season", "model", "model_out"]].mean()
    med = rd("arrive_scores.csv").groupby("target")[["recent", "last_year", "season", "model"]].median()
    out["ARR"] = md(["대상(가락시장, 2020~2026년)", "최근 물량 그대로", "작년 같은 때", "평년", "9차 예측", "월보를 더한 예측"], [[n, *[num(x, 1) for x in s.loc[t]]] for t, n in (("w", "앞으로 7일(품목 평균 오차 %)"), ("m1", "다음 달(품목 평균 오차 %)"))] + [[n, *[num(x, 1) for x in med.loc[t]], "—"] for t, n in (("w", "앞으로 7일(가운데 품목)"), ("m1", "다음 달(가운데 품목)"))])
    out |= {"ARR_W": num(s.model["w"], 1), "ARR_W0": num(s.recent["w"], 1), "ARR_M": num(s.model["m1"], 1), "ARR_M0": num(s.last_year["m1"], 1)}
    n = rd("national_scores.csv")
    names = {"도축_pork": "돼지 도축 마릿수", "도축_hanwoo": "한우 도축 마릿수", "수입_pork": "돼지고기 수입량", "수입_beef": "쇠고기 수입량", "수입_onion": "양파 수입량", "수입_garlic": "마늘 수입량", "재고_돼지_국내산": "돼지고기 재고(국내산)", "재고_돼지_수입산": "돼지고기 재고(수입산)"}
    out["NAT"] = md(["대상", "몇 달 뒤", "마지막 값 그대로", "작년 같은 달", "작년 × 최근 추세", "9차 식"], [[names[r.series], int(r.h), num(r["last"], 1), num(r.same_ly, 1), num(r.ly_x_recent, 1), num(r.ridge, 1)] for _, r in n[n.series.isin(names) & n.h.isin([1, 3])].iterrows()])
    crop = n[n.series.isin([f"생산_{c}" for c in ("양파", "마늘", "사과", "배", "배추", "무", "감자", "고구마", "대파", "쪽파", "시금치", "상추", "양배추", "당근", "토마토", "오이", "호박", "딸기", "수박", "참외", "풋고추", "감귤", "포도", "복숭아", "단감")])]
    out["CROP"] = md(["작물", "작년 생산량 그대로", "면적 × 5년 평균 단수", "면적 × 작년 단수"], [[r.series[3:], num(r.same_ly, 1), num(r.area_x_yield5, 1), num(r.area_x_yield1, 1)] for r in crop.itertuples()])
    out |= {"CROP0": num(crop.same_ly.mean(), 1), "CROP5": num(crop.area_x_yield5.mean(), 1)}
    k = rd("outlook_check.csv")
    k = k[k.k == 0].sort_values("corr", ascending=False)
    out["OUTLOOK"] = md(["품목", "건수", "순위상관", "방향 적중(%)", "월보 오차(%p)", "작년과 같다고 볼 때 오차(%p)"], [[ko.get(r["item"], r["item"]), int(r.n), num(r["corr"]), num(r.hit, 0), num(r.mae_outlook, 1), num(r.mae_same_as_ly, 1)] for _, r in k.iterrows()])
    al = k[k["item"] == "전체"].iloc[0]
    out |= {"OL_HIT": num(al.hit, 0), "OL_CORR": num(al["corr"])}
    u = rd("supply_value.csv")
    u = u[u.key != "cherry_daechu"]
    kinds = {"fruitveg": "과채류", "leaf": "엽근채류", "fruit": "과일", "spice": "깐마늘·양파", "grain": "서류"}
    rows = [[kinds.get(c, c), *[f"{q[q.target == t].gain_pct.median():+.1f}% (줄 {len(q[q.target == t])}개)" for t in ("D7", "NM")]] for c, q in u.groupby("cat")]
    out["KNOWN"] = md(["부류", "7일 뒤 오차 감소(가운데 줄)", "다음 달 오차 감소(가운데 줄)"], rows)
    top = u[(u.target == "NM") & (u.ci_high < 0) & u.key.isin(ITEM32.values())].sort_values("gain_pct", ascending=False).head(8)
    out["KNOWN_TOP"] = ", ".join(f"{ko[r.key]} {r.r9:.1f}→{r.r9_if_volume_known:.1f}%" for r in top.itertuples())
    fv = u[u["cat"] == "fruitveg"]
    out["KNOWN_FV7"], out["KNOWN_FVM"] = num(fv[fv.target == "D7"].gain_pct.median(), 0), num(fv[fv.target == "NM"].gain_pct.median(), 0)
    # ---- 앞선 신호와 품목 설명
    d, pr = rd("drivers.csv"), rd("item_profile.csv").set_index(["key", "target"])
    best = pd.concat([old, new]).set_index(["품목", "예측 기간"])
    cat = pd.read_csv(r8 / "series_meta.csv").set_index("key")["cat"]
    rows, asym = [], []
    for name, key in ITEM32.items():
        kk = "bulb_daeseo" if name == "통마늘" else key
        q = d[(d.key == kk) & (d.target == "D30") & d.stable].assign(a=lambda t: t.rho.abs()).sort_values("a", ascending=False).drop_duplicates("signal").head(3)
        if (kk, "D30") not in pr.index:
            rows.append([name, "표본 부족", "—", "—", "—", "—", NEED.get(cat.get(kk), "조사 재개 뒤 2년치 가격")])
            continue
        r = pr.loc[(kk, "D30")]
        b = best.loc[(name, "30일 뒤")]
        e = b["R9 MAPE"] if str(b["최종 권장 모델"]).startswith("9차") else b["R1~R8 최고 MAPE"]
        rows.append([name, ", ".join(f"{x.signal_ko}({'+' if x.rho > 0 else '−'}{abs(x.rho):.2f})" for x in q.itertuples()) or "안정된 신호 없음", f"{r.mape_when_rose:.1f} / {r.mape_when_fell:.1f}", f"정답이 {int(r.worst_month)}월일 때({r.worst_month_mape:.0f}%)", num(e, 1), b["최종 권장 모델"], NEED.get(cat.get(kk), "")])
    out["ITEMS"] = md(["품목", "30일 뒤 가격보다 앞서는 신호(순위상관)", "오를 때 / 내릴 때 오차(%)", "가장 크게 틀리는 때", "예상 오차(30일, %)", "권장 모델(30일)", "가장 필요한 정보"], rows)
    st = d[d.stable & d.key.isin(ITEM32.values()) & d.target.isin(["D7", "D30", "NM"])]
    c = st.groupby(["signal_ko", "target"]).size().unstack(fill_value=0)
    c["방향"] = st.groupby("signal_ko").rho.agg(lambda s: f"{(s > 0).sum()}곳에서 오름, {(s < 0).sum()}곳에서 내림")
    c = c.sort_values("D30", ascending=False)
    out["LEAD"] = md(["기준일에 보이는 신호", "7일 뒤와 안정된 관계인 품목 수", "30일 뒤", "다음 달", "그 뒤 가격의 방향"], [[i, *[int(r[t]) for t in ("D7", "D30", "NM")], r["방향"]] for i, r in c.iterrows()])
    del asym
    g = rd("auction_lag9.csv")
    g = g[g.key.isin(ITEM32.values())]
    top = g.sort_values("d0_1", ascending=False).head(6)
    out["LAG"] = md(["조사일 간격", "다음 조사일까지", "1→2번째", "2→3번째", "3→5번째", "5→10번째", "10→20번째"], [["품목 가운데값", *[f"{x:+.2f}" for x in g[["d0_1", "d1_2", "d2_3", "d3_5", "d5_10", "d10_20"]].median()]], *[[ko[r["key"]], *[f"{r[c]:+.2f}" for c in ("d0_1", "d1_2", "d2_3", "d3_5", "d5_10", "d10_20")]] for _, r in top.iterrows()]])
    # ---- 급등락
    p = rd("head_spike_prob.csv")
    p = p[(p.key != "cherry_daechu") & (p.event_blocks >= 6)]
    rows = []
    for (t, side), q in p.groupby(["target", "side"]):
        rows.append([{"D7": "7일 뒤", "D30": "30일 뒤", "NM": "다음 달"}[t], "급등" if side == "up" else "급락", len(q), num(q.rate.median(), 1), num(q.auc_r8.median(), 3), num(q.auc.median(), 3), f"{(q.auc >= 0.8).sum()}/{len(q)}", f"{(q.skill > 0).sum()}/{len(q)}"])
    out["SPIKE"] = md(["대상", "방향", "줄 수(사건 달 6개 이상)", "일어난 비율(%)", "8차 AUC(가운데)", "9차 AUC(가운데)", "AUC 0.80 이상", "기저율보다 나은 확률"], rows)
    out |= {"AUC_OK": str((p.auc >= 0.8).sum()), "AUC_N": str(len(p))}
    e = rd("head_spike_error.csv")
    e = e[e.key != "cherry_daechu"]
    rows = []
    for t in ("D7", "D30", "NM"):
        q = e[e.target == t].groupby("seg")[["r9", "r9s", "top10_r9", "top10_r9s"]].mean()
        g = lambda s, c="r9", q=q: f"{num(q.loc[s, c], 1)} → {num(q.loc[s, c + 's'], 1)}"
        rows.append([{"D7": "7일 뒤", "D30": "30일 뒤", "NM": "다음 달"}[t], g("up"), g("dn"), g("평상시"), g("전체"), g("전체", "top10_r9")])
    out["SPIKE_ERR"] = md(["대상", "급등 구간", "급락 구간", "평상시", "전체", "상위 10% 오차"], rows)
    life = pd.read_csv(r8 / "spike_life.csv")
    life = life[life.key.isin(ITEM32.values())]
    out["LIFE"] = md(["방향", "사건 수", "크기(가운데, %)", "30일 안에 되돌아옴", "60일", "90일"], [["급등" if s == "up" else "급락", int(q.events.sum()), num(q.size_pct.median(), 0), *[f"{(q[f'back{h}_pct'] * q.events).sum() / q.events.sum():.0f}%" for h in (30, 60, 90)]] for s, q in life.groupby("side", sort=False)])
    r = rd("head_range.csv")
    r = r[r.key != "cherry_daechu"]
    g = r.assign(ok=r.cov80.between(75, 85) * 100).groupby("target")[["cov80", "width80_pct", "ok"]].mean()
    out["RANGE"] = md(["대상", "80% 범위에 실제가 든 비율", "범위의 폭(현재 가격의 %)", "75~85%에 든 줄"], [[t, *[num(x, 0) + "%" for x in g.loc[t]]] for t in ("D7", "D30", "NM", "M3", "M6", "M12")])
    # ---- 부위
    c = rd("cuts9_pooled.csv").set_index(["base_day", "method"])
    for bd, n in ((31, "EOM"), (23, "D23")):
        out |= {f"CUT_{n}": num(c.mape[(bd, "avg9")]), f"CUT8_{n}": num(c.mape[(bd, "ecm8")]), f"CUTF_{n}": num(c.mape[(bd, "flat")]), f"CUTCI_{n}": f"{c.ci3_low[(bd, 'ecm8')]:+.2f}~{c.ci3_high[(bd, 'ecm8')]:+.2f}", f"CUTN_{n}": str(int(c.months[(bd, "avg9")]))}
    s = rd("cuts9_scores.csv")
    s = s[s.window == "head"]
    w1 = s[s.stage.str.startswith("도매")].pivot_table(index="part", columns=["base_day", "method"], values="mape")
    out["CUTS"] = md(["돼지 부위(국내산, 부분육 도매가)", "말일: 지난달 그대로", "말일: 8차", "말일: 9차", "23일: 지난달 그대로", "23일: 8차 식", "23일: 9차"], [[i, *[num(w1.loc[i, (b, m_)]) for b in (31, 23) for m_ in ("flat", "ecm8", "avg9")]] for i in ("삼겹살", "목심", "앞다리", "뒷다리", "등심")])
    q = s[s.stage.str.startswith("소매") & (s.base_day == 23)].pivot_table(index=["species", "origin_type", "part"], columns="method", values="mape")
    out["RETAIL"] = md(["축종", "원산지", "부위·등급", "마지막 값 그대로", "최근 7일 평균", "9차 식"], [[{"pork": "돼지", "beef": "소"}[i[0]], i[1], i[2] if len(set(i[2].split())) > 1 else i[2].split()[0], *[num(r_[m_]) for m_ in ("now", "ma7", "ret9")]] for i, r_ in q.iterrows()])
    pork = q.loc[("pork", "국내산")]
    out["PORK_RET"] = f"{pork['now'].mean():.2f}% → {pork.ret9.mean():.2f}%"
    x = rd("fx9.csv")
    out["FX"] = md(["단계", "대상", "달 수", "원인이 10% 오를 때, 같은 달(%)", "여섯 달 누적(%)", "90% 구간"], [[r.step, r["item"], int(r.n), f"{(1.1 ** r.x_same - 1) * 100:+.1f}", f"{r.effect_10pct:+.1f}", f"{r.effect_10pct_lo:+.1f}~{r.effect_10pct_hi:+.1f}"] for _, r in x.iterrows()])
    x1 = x[x.step.str.startswith("환율")]
    out["FX_SENS"] = md(["환율 상승", "쇠고기 뼈 없는 것의 원화 원가(여섯 달 누적)", "돼지고기 냉장의 원화 원가"], [[f"{s_}%", *[f"{x1.loc[x1['item'] == i, f'effect_{s_}pct'].iat[0]:+.1f}% ({x1.loc[x1['item'] == i, f'effect_{s_}pct_lo'].iat[0]:+.1f}~{x1.loc[x1['item'] == i, f'effect_{s_}pct_hi'].iat[0]:+.1f})" for i in ("쇠고기 뼈 없는 것", "돼지고기 냉장(기타 부위)")]] for s_ in (1, 5, 10)])
    y = rd("asym9.csv")
    y = y[(y.species == "pork") | y.part.str.contains("등심|안심")]
    out["ASYM"] = md(["축종", "단계", "부위", "경락가 10% 오를 때(%)", "10% 내릴 때(%)", "차이의 90% 구간(%p)"], [[{"pork": "돼지", "beef": "한우"}[r.species], r.stage, r.part, f"{r.u * 10:+.1f}", f"{-r.d * 10:+.1f}", f"{r.gap_lo * 10:+.1f}~{r.gap_hi * 10:+.1f}"] for r in y.itertuples()])
    # ---- 경제
    e = rd("econ9.csv")
    b = e[(e.cost_level == "보통")]
    good = b[(b.forecast_ci_low > 0)].drop_duplicates(["key", "decision"]).sort_values("forecast_extra_pp", ascending=False)
    out["ECON"] = md(["쓰는 사람", "결정", "품목", "예측 없는 최선의 규칙(%)", "9차 예측 규칙(%)", "더 아낀 폭(%p)", "90% 구간", "앞날을 다 알 때(%)"], [["음식점·소매점" if r.user in ("음식점", "소매점") else r.user, r.decision, ko.get(r.key, r.ko), num(r.plain_pct), num(r.forecast_pct), num(r.forecast_extra_pp), f"{r.forecast_ci_low:+.2f}~{r.forecast_ci_high:+.2f}", num(r.oracle_pct)] for r in good.itertuples()])
    u1 = b.drop_duplicates(["key", "decision"])
    out |= {"ECON_OK": str(len(good)), "ECON_N": str(len(u1)), "ECON_LOSS": str((u1.forecast_ci_high < 0).sum())}
    hi = e[(e.cost_level == "높음") & (e.forecast_ci_low > 0)].drop_duplicates(["key", "decision"])
    out["ECON_HIGH"] = ", ".join(ko.get(k, k) for k in hi.key) or "없음"
    # ---- 정의, 실전
    df = rd("definition9.csv")
    df = df[df.key.isin([*ITEM32.values(), "bulb_daeseo"])]
    out["DEF"] = md(["품목", "품종·종류", "등급", "단위", "가격", "조사 도시(최근)", "도시 수"], [[ko.get(r.key, r.ko), r.variety, r.grade, r.unit, r.price_type, r.city_names_recent if isinstance(r.city_names_recent, str) else "—", num(r.cities_recent, 0)] for r in df.itertuples()])
    v = rd("live/live_summary.csv")
    v["version"] = v.version.fillna("") if "version" in v else ""
    out["LIVE"] = md(["차수", "모델 버전", "구분", "기록", "채점"], [[r["round"], r.version or "—", r.status, int(r.records), int(r.scored)] for _, r in v.iterrows()])
    out["LIVE_TOTAL"], out["LIVE_PURE"] = f"{int(v.records.sum()):,}", f"{int(v[v.status == '순수 미래'].records.sum()):,}"
    lv = rd("live_latest.csv")
    t = lv.pivot_table(index="series", columns="target_name", values="predicted_price")
    cur, obs, unit = lv.groupby("series").current_price.first(), lv.groupby("series").observed_at.first(), lv.groupby("series").unit.first()
    rows = [[k, unit[e_], obs[e_], *[f"{x:,.0f}" for x in (cur[e_], *t.loc[e_, ["d7", "d30", "m1", "m3", "m6", "m12"]])]] for k, e in ITEM32.items() for e_ in ["bulb_daeseo" if k == "통마늘" else e] if e_ in t.index]
    out["NEXT"] = md(["품목", "단위", "마지막 조사일", "그날 가격", "7일 뒤", "30일 뒤", "2027년 1월 평균", "3월 평균", "6월 평균", "12월 평균"], rows)
    out["NEXT_N"] = str(len(rows))
    missing = [k for k, e in ITEM32.items() if ("bulb_daeseo" if k == "통마늘" else e) not in t.index]
    out["NEXT_OFF"] = ", ".join(missing)
    del dev
    return out


SHORT = {"D7": "7일", "D30": "30일", "NM": "다음 달", "M3": "3개월"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    a = ap.parse_args()
    f = facts(a.work, a.r8)
    for src, dst in (("report_template.md", "FARMPRICE_R9_COMPREHENSIVE_REPORT.md"), ("support_template.md", "FARMPRICE_R9_SUPPORT_DOCS.md")):
        if not (DOCS / src).exists():
            continue
        t = (DOCS / src).read_text(encoding="utf-8")
        t = re.sub(r"\{\{(\w+)\}\}", lambda m: f[m[1]], t)
        (DOCS / dst).write_text(t, encoding="utf-8")
        print(dst, len(t))


if __name__ == "__main__":
    main()
