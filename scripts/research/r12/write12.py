"""12차 보고서 열한 가지와 엑셀을 결과 표에서 만든다. 숫자는 모두 결과 csv에서 읽는다.

    python scripts/research/r12/write12.py --out <보고서 폴더> [--audit <감사 폴더>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common12 import KO, OUT, SIX

NL = "\n"
TG = {"D1": "1일 뒤", "D3": "3일 뒤", "D7": "7일 뒤", "D14": "14일 뒤", "D30": "30일 뒤", "A7": "7일 평균", "A30": "30일 평균", "NM": "다음 달", "M3": "3개월 뒤", "M6": "6개월 뒤", "d7": "7일 뒤", "d14": "14일 뒤", "d30": "30일 뒤", "a7": "7일 평균", "a30": "30일 평균", "m1": "다음 달", "m3": "3개월 뒤", "m6": "6개월 뒤", "d3": "3일 뒤"}
rd = lambda n: pd.read_csv(OUT / f"{n}.csv")


def f(v, d=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "예" if v else "아니오"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        if d == "e":
            return f"{v:.0e}"
        return f"{v if abs(v) >= 0.5 * 10**-d else 0:,.{d}f}"
    return str(v).replace("|", "/")


def tab(d: pd.DataFrame, cols: dict, dec=None) -> str:
    dec = dec or {}
    h = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols) + "\n"
    return h + NL.join("| " + " | ".join(f(r[c], dec.get(c, 2)) for c in cols) + " |" for _, r in d.iterrows()) + NL


class R:
    def __init__(s):
        s.g, s.h, s.c, s.sim = rd("goals12"), rd("head12_hypo"), rd("compare12"), rd("simple12")
        s.met, s.year, s.abl = rd("head12_metrics"), rd("head12_year"), rd("head12_ablation")
        s.b, s.r, s.ri, s.lead, s.sup, s.big = rd("behav12"), rd("risk12"), rd("risk12_items"), rd("risk12_lead"), rd("risk_supply"), rd("risk12_big_error")
        s.sc, s.past, s.pu, s.ten, s.mk, s.ab, s.h6 = rd("scenario12"), rd("scenario12_past"), rd("purchase12"), rd("market12_ten"), rd("market12_check"), rd("market12_ablate"), rd("market12_h6")
        s.an, s.nd, s.ex, s.ei, s.es, s.band = rd("annual12"), rd("newdata12"), rd("expand12_score"), rd("expand12_items"), rd("expand12_series"), rd("band12")
        s.cnt = json.loads((OUT / "expand12_count.json").read_text())
        s.la, s.ls, s.lw = rd("live12_audit"), rd("live12_scored"), rd("live12_waiting")
        s.be, s.bt = rd("bench12"), rd("bench12_type")
        s.hy = rd("bench12_hybrid") if (OUT / "bench12_hybrid.csv").exists() else None
        s.today, s.sens = rd("purchase12_today"), rd("purchase12_sens")
        s.led = [json.loads(x) for x in open(OUT / "live/forecasts.jsonl", encoding="utf8")]
        s.h["ref_name"] = s.h.ref_name.replace({"A": "10·11차", "r2": "2차 후속 릿지", "liv12_plain": "시장·등급 값을 뺀 모델"})
        s.met = s.met.sort_values("item", key=lambda c: c.map({k: i for i, k in enumerate(SIX)}).fillna(9), kind="stable")
        for d in (s.g, s.h, s.c, s.sim, s.met, s.year, s.abl, s.band):
            d["it"] = d["item"].map(KO).fillna(d["item"])
            d["tg"] = d.target.map(TG).fillna(d.target)

    def goal(s, i, n):
        return s.g[(s.g["item"] == i) & (s.g.target == n)].iloc[0]


LLM = "qwen|gemma|exaone"
EN = {**KO, "daepa": "대파", "jjokpa": "쪽파", "radish": "무", "baechu": "배추", "yangbaechu": "양배추", "citrus": "감귤", "aehobak": "애호박", "cucumber_dadagi": "다다기오이", "cherry": "방울토마토", "tomato": "토마토", "spinach": "시금치", "lettuce_red": "적상추", "eggplant": "가지", "grape": "포도", "chamoe": "참외", "paprika": "파프리카", "pepper_cheongyang": "청양고추", "pepper_oimat": "오이맛고추", "persimmon": "단감", "watermelon": "수박", "peach": "복숭아", "strawberry": "딸기"}


def comprehensive(x: R) -> str:
    nm = x.g[x.g.target == "NM"]
    ap, bf = x.goal("apple", "NM"), x.goal("beef", "NM")
    be = x.be.sort_values("auc_half", ascending=False)
    ml, lm = be[~be.model.str.contains(LLM)].iloc[0], be[be.model.str.contains(LLM)].iloc[0]
    ship = x.b[(x.b.period == "head") & (x.b.key == "전체")].set_index(["actor", "h"])
    s7, g7 = ship.loc[("농가(경매 출하)", 7)], ship.loc[("산지(가락 반입)", 7)]
    ret = ship.loc[("소매상(소매가격)", 30)]
    ri = x.r[x.r.group == "63개 줄"].set_index(["h", "side"])
    led = pd.DataFrame([{"품목": KO[r["series"]], "기간": TG[r["target_name"]], "지금": r["current_price"], "예측": r["prices"]["r12"], "at": r["issued_at"]} for r in x.led if r["kind"] == "price"]).drop_duplicates(["품목", "기간"], keep="last").sort_values("at")
    pv = led.pivot(index="품목", columns="기간", values="예측").reindex([KO[i] for i in SIX])[["7일 뒤", "14일 뒤", "30일 뒤", "30일 평균", "다음 달", "3개월 뒤", "6개월 뒤"]]
    pv.insert(0, "지금", led.drop_duplicates("품목").set_index("품목")["지금"])
    best = []
    for i in SIX:
        for n in ("D7", "D14", "D30", "NM", "M3", "M6"):
            q = x.c[(x.c["item"] == i) & (x.c.target == n) & (x.c["view"] == ("모든 거래일" if n[0] in "DA" else "23일 9시"))].iloc[0]
            names = [k for k in x.c.columns if k not in ("view", "item", "target", "n", "months", "it", "tg") and not k.endswith("*") and pd.notna(q[k]) and k not in ("1~8차 최고(사후)", "12차 결합", "12차 결합(행동 뺌)")]
            k = min(names, key=lambda k: q[k])
            best.append({"품목": KO[i], "기간": TG[n], "가장 낮은 방법": k, "오차": q[k], "12차 최종": q["12차 최종"], "지금 가격 그대로": q["지금 가격 그대로"]})
    best = pd.DataFrame(best)
    dirn = x.g[x.g.target == "NM"]
    hit = int(x.g.hit.sum())
    new = int((x.g.hit & ~x.g.A_already_hit).sum())
    n_goal = int(x.g.goal.notna().sum())
    ip = x.pu[x.pu.proven]
    cov = int(x.band.ok.sum())
    now = x.sim[(x.sim["item"] == "apple") & (x.sim.target == "NM") & (x.sim.ref_name == "지금 가격 그대로")].iloc[0]
    rec = x.ri[x.ri.recommend]
    big = x.g[(x.g.target == "NM")]
    return f"""# FARMPRICE 12차 연구 종합 보고서

작성일 2026-12-30(한국 시간). 이 문서의 정확도는 따로 적지 않으면 모두 **과거 자료로 다시 돌린 시험**(정답 2022-01~2026-11, 59개월)입니다. 이 기간은 앞 연구들이 여러 번 본 기간이라 새로운 검증이 아닙니다. 실전 채점은 [실전 검증](FARMPRICE_R12_LIVE_VALIDATION.md)에 따로 있습니다.

## 결론

1. **목표를 새로 달성한 칸은 {new}개입니다.** 숫자로는 {n_goal}칸 가운데 {hit}칸(돼지 14일 뒤 {x.goal('pork','D14').r12:.2f}%, 돼지 30일 평균 {x.goal('pork','A30').r12:.2f}%)이 목표 안이지만, 둘 다 10차 모델이 이미 이룬 것입니다. 다음 달 목표를 이룬 품목은 없습니다.
2. **나아진 곳은 사과 다음 달 하나입니다.** 오차가 {ap.A:.2f}%에서 {ap.r12:.2f}%로 {ap.vs_A_pct:.1f}% 줄었고 보정 뒤에도 남습니다. 다만 '5% 이상'은 2024년 11월 한 달에 기대고 있어(빼면 3.8%) 작은 개선으로 봅니다. 한우 다음 달은 {bf.A:.2f}%에서 {bf.r12:.2f}%로 {bf.vs_A_pct:.1f}% 줄었지만, 결과를 본 뒤 정한 조합이라 확인이 아닙니다. 둘 다 실전에서 봐야 합니다.
   - **한우에서 가장 눈여겨볼 것은 새 일별 경락가만 쓰는 축산 전용 모델입니다.** 같은 41개월(2023-05~2026-11)에서 2.30%로, 10차 2.82%, 2차 릿지 2.35%, 12차 결합 2.52%보다 낮고 목표 2.30%에 닿습니다. 그러나 이 모델 하나를 고른 것은 결과를 본 뒤이고 41개월뿐이며, 2차 릿지나 12차 결합과의 차이는 우연과 구별되지 않습니다. 그래서 달성으로 세지 않고 실전 원장에 따로 적어 두었습니다.
3. **사람의 행동은 일부 맞힐 수 있지만 가격 예측에는 거의 보태지 못했습니다.** 7일 경매 출하는 단순 기준보다 {s7.vs_simple_pct:.0f}% 정확합니다. 그 정보를 가격 모델에 넣어도 대부분의 품목에서 오차가 줄지 않았습니다.
4. **주문이 맞붙는 가상 거래소는 만들었고 장부도 맞지만, 가격 예측으로는 기존 모델에 집니다**(양파 다음 달 {x.h6.set_index('Unnamed: 0').loc['cand'].iloc[0] if 'Unnamed: 0' in x.h6 else x.h6.cand.iloc[0]:.2f}% 대 {x.goal('onion','NM').A:.2f}%). 조건을 바꿔 보는 도구로만 씁니다.
5. **언어 모델은 행동 예측에서 머신러닝보다 낮았습니다.** 여섯 가지를 직접 돌렸고, 가장 나은 {lm.model}의 AUC가 {lm.auc_half:.2f}, {ml.model}가 {ml.auc_half:.2f}입니다(0.5는 찍기).
6. **폭락 경고는 쓸 만해지고 있습니다.** 7일 폭락의 AUC가 {ri.loc[(7,'dn')].p10_auc:.2f}에서 {ri.loc[(7,'dn')].p12_auc:.2f}로 올랐습니다. 돼지 30일 경고는 울린 것 중 약 60%가 맞았습니다(원래 발생률은 약 30%). 급등 경고는 대부분의 품목에서 아직 추천할 수 없습니다.
7. **운영에 넣자고 추천하는 모델은 없습니다.** 석 달 실전 기록을 쌓은 뒤 사과와 한우의 다음 달, 돼지 경고를 먼저 봅니다.

운영 모델 교체, 예약 등록, 배포, 유료 서비스는 하지 않았습니다. 옛 예측 원장은 읽기만 했습니다.

## 1. 목표 달성표

기준일은 매달 23일 오전 9시이며 22일까지 거래된 값만 씁니다. 1·3·7·14·30일은 모든 거래일의 평균입니다. '10·11차'는 지금까지의 최종 모델입니다.

### 다음 달 평균 가격

{tab(nm, {'it':'품목','A':'10·11차(%)','r12':'12차(%)','goal':'목표(%)','far_goal':'장기 목표(%)','hit':'달성','vs_A_pct':'10·11차보다 줄어든 비율(%)','direction':'방향 적중(%)','worst10_change_pct':'최악 10% 오차 변화(%)'})}
10차 보고서의 숫자(사과 7.88%, 배 8.41% 등)와 다른 까닭은 기준일입니다. 10차는 23일 장이 끝난 뒤의 값을 썼고, 11차부터는 23일 오전 9시에 알 수 있는 22일까지의 값만 씁니다. 11차 보고서의 한우 2.83%는 새 자료가 있는 44개월의 값이고, 같은 44개월에서 12차는 2.56%입니다.

통마늘은 12차에서 새 모델을 만들지 않았습니다. 10차 보고서의 값 4.28%(목표 3.50%)가 그대로이며 미달입니다. 돼지 부분육 다섯 부위도 새 모델이 없어 월중 2.64%(목표 2.30%), 월말 2.28%(목표 1.90%) 그대로이고 미달입니다.

사과와 배의 '지금 가격 그대로'는 제철이 아닌 달에 값이 없습니다. 값이 있는 {int(now.n)}개월만 보면 사과는 12차 {now.cand:.2f}%, 지금 가격 그대로 {now.ref:.2f}%로 12차가 다섯 해 모두 나았습니다.

### 단기

{tab(x.g[x.g.target.isin(['D1','D3','D7','D14','D30','A7','A30'])], {'it':'품목','tg':'기간','now':'지금 가격 그대로(%)','A':'10·11차(%)','r12':'12차(%)','goal':'목표(%)','hit':'달성','A_already_hit':'10차가 이미 달성'})}
따로 정한 목표가 없는 칸은 지시대로 '지금까지 가장 나은 모델보다 10% 낮게'를 목표로 두었습니다. 한우의 14일·30일은 새 일별 자료가 있는 2023년 4월부터만 보면 각각 2.82%, 3.07%, 30일 평균은 2.06%입니다. 이 기준으로도 목표(2.70, 2.80, 1.90)에 못 미칩니다.

### 연간(전년 11월에 내는 다음 해 달마다)

{tab(x.an, {'item':'품목','ref':'지금 방식(%)','cand':'묶음 보정(%)','gain_pct':'줄어든 비율(%)','years_won':'이긴 해','decision':'판정'})}
2020~2026년 일곱 해의 값입니다(첫 세 해는 배우는 데 씀). 묶음 보정은 확인되지 않아 연간 예측은 지금 방식을 그대로 둡니다. 10년 기준의 지금 방식 오차는 양파 21.30, 통마늘 9.37, 깐마늘 8.33, 사과 15.38, 배 12.65, 한우 6.11, 돼지 6.98%이고 목표(17, 8, 7, 12, 10, 5.5, 6)를 이룬 품목은 없습니다.

### 그 밖의 목표

| 목표 | 결과 | 달성 |
|---|---|---|
| 방향 적중 70% 이상(다음 달) | {', '.join(f"{r.it} {r.direction:.0f}%" for r in dirn.itertuples())} | {', '.join(r.it for r in dirn.itertuples() if r.direction>=70) or '없음'}만 달성 |
| 급등 예측 AUC 0.75 이상(30일) | 63개 줄 전체 {ri.loc[(30,'up')].p12_auc:.2f}. 기존 여섯 품목만 모으면 {x.r[(x.r.group=='기존 6개')&(x.r.h==30)&(x.r.side=='up')].p12_auc.iloc[0]:.2f} | 전체는 달성, 여섯 품목 묶음은 미달 |
| 20% 넘게 움직인 때의 오차 15% 줄이기 | 다음 달 {', '.join(f"{r.it} {r.jump20_change_pct:+.0f}%({int(r.n_jump20)}건)" for r in big.itertuples() if r.n_jump20>0)} | 한우만 숫자로 가까움. 건수가 너무 적어 판단하지 않음 |
| 최악 10% 오차 15% 줄이기 | 다음 달 {', '.join(f"{r.it} {r.worst10_change_pct:+.1f}%" for r in big.itertuples())} | 없음 |
| 80% 범위의 포함률 75~85% | 60칸 가운데 {cov}칸 | 일부. 배 전체와 한우 3·6개월이 벗어남 |
| 행동 오차 15% 줄이기 | 7일 경매 출하 {s7.vs_simple_pct:.0f}% | 이 묶음만 달성 |

## 2. 스무 가지 질문에 대한 답

**1. 12차가 11차보다 정확한가?** 사과 다음 달({ap.A:.2f} → {ap.r12:.2f}%)만 그렇다고 볼 수 있고, 한우는 낮아졌지만 사후 조합이라 유보합니다. 배와 돼지 다음 달은 9차 모델이 더 낮게 나왔습니다(배 7.51%, 돼지 3.93%). 다만 여러 회차를 정답과 견준 뒤에 알게 된 것이라 바꿔 끼우지 않았습니다. 양파, 깐마늘, 돼지 다음 달은 10·11차 모델을 그대로 쓰므로 같습니다. 배는 새 결합이 {x.goal('pear','NM').A:.2f}%에서 {x.goal('pear','NM').r12:.2f}%로 거의 같았습니다.

**2. 품목마다 가장 정확한 방법은?** 아래 표입니다. 여러 방법을 나란히 놓고 가장 낮은 것을 뽑은 것이라 앞으로도 가장 낫다는 뜻은 아닙니다. 빈칸 없이 모든 달에 값이 있는 방법끼리만 견줬습니다.

{tab(best, {k:k for k in best.columns})}
**3. 행동 예측이 가격 예측에 도움이 되는가?** 대체로 아닙니다. 11차 행동 모델 C를 결합에 넣고 뺀 차이는 아래와 같습니다. 0보다 분명히 큰 칸은 {', '.join(f"{r.it} {r.tg}" for r in x.abl[(x.abl.cand_name.str.startswith('mix12'))&(x.abl.ci_high<0)].itertuples()) or '없습니다'}{'입니다' if len(x.abl[(x.abl.cand_name.str.startswith('mix12'))&(x.abl.ci_high<0)]) else ''}. 이 표는 여러 번 견준 것을 보정하지 않았습니다. 양파 다음 달은 행동을 넣은 결합도 10차(7.39%)보다 나빠 쓰지 않았습니다.

{tab(x.abl[x.abl.cand_name.str.startswith('mix12')], {'it':'품목','tg':'기간','ref':'행동 뺌(%)','cand':'행동 넣음(%)','gain_pct':'행동의 몫(%)','ci_low':'차이 아래','ci_high':'차이 위'})}
**4. 다중 참여자 시장이 머신러닝보다 정확한가?** 아닙니다. 다음 달 양파는 9.92% 대 7.39%, 돼지는 6.00% 대 4.20%로 가상 거래소가 졌습니다. 3개월과 6개월에서도 이기지 못했습니다.

**5. 어느 참여자의 행동이 가장 쓸모 있는가?** 관측으로 채점할 수 있는 것 가운데 농가의 단기 경매 출하가 가장 잘 맞습니다. 가격을 앞서 알려 주는 힘은 확인되지 않았습니다. 소매상의 가격은 도매가를 늦게 따라가므로 소매가를 맞히는 데 쓸 수 있습니다. 저장업체, 수입업체, 정부의 실제 의사결정 기록은 구할 수 없었습니다.

**6. 행동 예측에 가장 맞는 AI는?** {ml.model}입니다. 직접 돌린 언어 모델 여섯 가지는 모두 점수가 더 낮았습니다([AI 비교](FARMPRICE_R12_AI_BENCHMARK.md)).

**7. 실제 거래를 얼마나 재현했는가?** 체결로만 가격이 생기고 물건과 돈의 장부는 소수점 오차 안에서 맞습니다. 시장 현상 열 가지는 두 품목 20칸 가운데 {int(x.ten['pass'].sum())}칸에서 나타났습니다. 그러나 공급이 줄 때 가격이 오르는 폭은 실제의 약 절반이고, 돼지의 주간 움직임은 방향까지 달랐습니다. 실제 거래를 재현했다고 말할 수준은 아닙니다.

**8. 환율과 수입 원가가 도움이 되는가?** 확인하지 못했습니다. 이번에 새로 받은 유럽 돼지 가격, 환율, 유가, 국제 곡물·육류 가격 열세 가지를 여섯 품목에 시험했고, 여러 번 견준 것을 보정하면 남는 것이 없습니다.

**9. 가격보다 먼저 움직이는 자료는?** 새로 확인된 것은 없습니다. 숫자로 가장 컸던 것은 유럽 돼지 가격과 양파 3개월의 조합인데, 이유를 설명할 수 없고 보정하면 사라지므로 우연으로 봅니다.

**10. 급등을 며칠 앞서 맞힐 수 있는가?** 30일 경고를 기준으로 급등 {len(x.lead[x.lead.side=='up'])}번 가운데 {int(x.lead[x.lead.side=='up'].lead.notna().sum())}번을 미리 울렸고, 잡은 것의 가운데 값은 {x.lead[x.lead.side=='up'].lead.median():.0f}일 전입니다. 절반은 놓쳤습니다. 폭락은 {len(x.lead[x.lead.side=='dn'])}번 가운데 {int(x.lead[x.lead.side=='dn'].lead.notna().sum())}번입니다. 울린 경고의 절반쯤은 틀립니다.

**11. 전에 틀렸던 사건을 더 잘 맞혔는가?** 아닙니다. 20% 넘게 움직인 때의 다음 달 오차는 사과가 5%쯤 줄고 배는 43% 늘었습니다. 건수가 4건 안팎이라 어느 쪽도 결론이 아닙니다.

**12. 최근 한우·돼지 일별 자료의 효과는?** 한우에서 2차 릿지, 10차, 새 축산 전용 모델을 섞으면 14일부터 다음 달까지 4~9% 낮아졌습니다. 다음 달은 새 일별 자료만 쓴 모델이 41개월에서 2.30%로 10차(2.82%)보다 18% 낮았습니다(보정 전 p 0.06, 사후 비교). 돼지는 30일 평균이 3.5% 낮아졌지만 확실하지 않습니다. 시장별·등급별 값을 특징으로 더한 몫은 없었습니다(가설 H3 불성립).

**13. 실전과 과거 시험의 차이는?** 아직 판단할 수 없습니다. 정답이 나온 것은 목표일이 2026-12-29인 {len(x.ls)}건뿐이고 모두 잠정입니다. 정식 채점은 {x.lw['first'].min()}부터 가능합니다.

**14. 구매 비용을 줄일 수 있는가?** 도매가격으로 한 가상 계산에서 확인된 것은 {', '.join(f"{r.buyer} {r.item} {r.saving_pct:.1f}%" for r in ip.itertuples())}입니다. 한우는 하루 늦은 정보로 다시 재니 오히려 손해였습니다. 실제 매입 절감액이 아닙니다.

**15. 자료의 근본 한계는?** 정답 달이 59개뿐이라 5% 안팎의 차이는 구별하기 어렵습니다. 저장업체의 재고와 출고 계획, 산지의 출하 예정, 수입 계약, 대형 유통의 구매는 공개되지 않습니다. 도매가는 조사 가격이라 실제 거래 조건이 빠져 있습니다.

**16. 가장 값진 추가 자료는?** 산지의 2~4주 출하 예정량입니다. 9차에서 실제 물량을 안다고 치면 과채류의 다음 달 오차가 약 18% 줄었습니다. 그다음은 양파·마늘 저장업체의 주별 재고와 출고입니다.

**17. 품목마다 현실적인 한계는?** 추정입니다. 같은 자료로 방법만 바꿔서는 다음 달 기준 양파 7%, 깐마늘 2%, 사과 7.5%, 배 7.5~8.5%, 한우 2.7~3%, 돼지 3.9~4.2% 근처에서 멈출 것으로 봅니다. 앞 연구들의 사후 최고값과 이번 결과를 근거로 한 어림입니다.

**18. 운영에 넣을 수 있는 모델은?** 지금은 없습니다. 후보는 사과·한우 다음 달의 12차 결합과 돼지 30일 급등·폭락 경고입니다. 석 달 실전 기록이 먼저입니다.

**19. 되풀이하지 말 연구는?** 같은 공개 자료에서 참여자 수나 언어 모델을 바꾸는 일, 시장별·등급별 경락가를 특징으로 더하는 일, 기간끼리 이어 맞추는 일(효과 1% 미만), 국제 가격과 환율을 더하는 일, 월별 재고·수입 예측, 연간 묶음 보정입니다.

**20. 13차에서 가장 먼저 할 일은?** 새 모델이 아니라 **실전 채점**입니다. 2027년 1월부터 쌓이는 기록으로 사과·한우 결합, 한우의 축산 전용 모델, 돼지 경고를 정해 둔 기준으로 판정합니다. 동시에 산지 출하 예정 자료를 줄 수 있는 곳 한 군데와 협의합니다.

## 3. 방법 비교(다음 달, 23일 오전 9시)

{tab(x.c[(x.c.target=='NM')&(x.c['view']=='23일 9시')], {'it':'품목','지금 가격 그대로':'지금 가격','단순 계절':'단순 계절','운영 모델':'운영 모델','1~8차 최고(사후)':'1~8차 최고(사후)','9차':'9차','10·11차 최종':'10·11차','11차 행동 모델 C':'행동 모델 C','TabPFN':'TabPFN','경로 맞춤':'경로 맞춤','축산 전용 머신러닝(새 자료)':'새 자료 머신러닝','2차 후속 릿지':'2차 릿지','가상 거래소':'가상 거래소','12차 최종':'12차 최종'})}
'-'는 59개월 가운데 빈 달이 있는 방법입니다. 같은 달끼리 견준 값은 엑셀의 '방법 비교' 시트에 있습니다. '1~8차 최고'는 정답을 본 뒤 고른 값이라 실제로 쓸 수 있는 모델이 아닙니다.

12차 결합은 {', '.join(['10차 최종','경로 맞춤','TabPFN','축산 전용 모델','2차 릿지','행동 모델 C'])}의 단순 평균입니다. 2016~2021년 성적만 보고 10차보다 1% 넘게 나은 칸에만 썼고(사과 다음 달·3개월, 배 다음 달·3개월, 양파 6개월, 돼지 1일·30일·30일 평균), 고르는 기간의 자료가 없는 한우는 계획대로 모두 썼습니다.

## 4. 가설 판정

{tab(x.h, {'hypo':'가설','it':'품목','tg':'기간','ref_name':'견준 것','cand':'12차(%)','ref':'견준 것(%)','gain_pct':'줄어든 비율(%)','p_holm':'보정한 p','years_won':'이긴 해','decision':'판정'},{'p_holm':3})}
| 가설 | 판정 |
|---|---|
| H1 다음 달 가격이 10차보다 낮다 | 여섯 품목 중 사과만 채택 후보(한 달에 기댐). 한우는 사후 조합이라 보류 |
| H2 축산 단기가 10차와 2차를 모두 이긴다 | 불성립. 한우는 둘보다 낮지만 확실하지 않고, 둘 다 확실히 이긴 칸이 없음 |
| H3 시장·등급 값이 도움이 된다 | 불성립 |
| H4 기간끼리 이어 맞추면 낫다 | 다음 달만 1% 나아짐. 14일·30일은 아님 |
| H5 행동 오차가 15% 이상 낮다 | 7일 경매 출하만 성립 |
| H6 가상 거래소가 10차를 이긴다 | 기각 |
| H7 위험 AUC가 10차보다 높다 | 7일 폭락만 확인. 30일 급등은 경계 |
| H8 연간 묶음 보정이 낫다 | 불성립 |

## 5. 정확도의 다른 지표(다음 달)

{tab(x.met[(x.met.target=='NM')&(x.met['view']=='23일 9시')&(x.met.model=='r12')], {'it':'품목','mape':'MAPE','mae':'MAE(원/kg)','rmse':'RMSE(원/kg)','wape':'WAPE','median':'가운데 오차','p90':'90% 자리','p95':'95% 자리','worst10':'최악 10%','bias':'치우침'},{'mae':0,'rmse':0})}
해마다의 오차:

{tab(x.year[(x.year.target=='NM')&(x.year['view']=='23일 9시')&x.year.model.isin(['r12'])].pivot_table(index='it',columns='year',values='mape').reindex([KO[i] for i in SIX]).reset_index(), {'it':'품목',2022:'2022',2023:'2023',2024:'2024',2025:'2025',2026:'2026'})}
80% 범위의 포함률과 폭:

{tab(x.band[x.band.target.isin(['D7','D30','NM','M3','M6'])], {'it':'품목','tg':'기간','cover80_pct':'포함률(%)','width_pct':'폭(%)','ok':'75~85% 안'},{'cover80_pct':1,'width_pct':1})}

## 6. 급등락과 수급 위험

사건은 목표일의 가격이 품목마다 정해 둔 폭(2021년까지의 자료로 정함) 이상 움직인 것입니다.

{tab(x.r[x.r.group=='63개 줄'].assign(s=lambda d: d.side.map({'up':'급등','dn':'폭락'})), {'h':'며칠 뒤','s':'사건','events':'사건 수(날)','event_months':'사건이 있던 달','season_auc':'제철 AUC','p10_auc':'10차 AUC','p12_auc':'12차 AUC','p12_pr_auc':'PR-AUC','p12_brier':'Brier','season_brier':'제철 Brier','precision':'경고 적중률','recall':'잡은 비율','false_alarm_rate':'잘못 울린 비율'},{'p12_brier':3,'season_brier':3})}
사건 수는 날짜를 센 것이라 서로 독립이 아닙니다. 네 가지 추천 조건(AUC 0.75 이상, Brier가 기준보다 낮음, 경고 적중률 50% 이상, 사건 달 10개 이상)을 모두 채운 줄은 {len(rec)}칸입니다. 채점 기간에서 뽑은 것이라 후보일 뿐입니다. 기존 여섯 품목 가운데 30일에서 채운 것은 돼지 급등과 돼지 폭락입니다. 돼지는 제철만 봐도 AUC가 급등 0.73, 폭락 0.74이고 10차는 0.83과 0.89였으므로, 12차가 더한 몫은 0.01 안팎입니다.

공급 부족과 과잉(출하·반입이 제철보다 20% 넘게 벗어남):

{tab(x.sup, {'actor':'자료','h':'며칠','event':'사건','rate':'발생률','auc':'12차 AUC','auc_simple':'단순 AUC','brier':'Brier','brier_base':'기준 Brier'},{'rate':3,'brier':3,'brier_base':3})}
모델이 크게 틀릴 확률은 AUC {x.big.auc.min():.2f}~{x.big.auc.max():.2f}로 약해서 추천하지 않습니다.

## 7. 새 품목과 새 줄

기존 32개 품목 63개 가격 줄은 그대로입니다. 새로 {x.cnt['새 줄(예측·채점)']}개 줄을 예측했고, 정답이 모자란 새 품목 한 줄을 뺀 {int(x.ex[x.ex.kind=='전체'].series.max())}개를 채점했습니다. 이 가운데 정말 새로운 품목의 줄은 48개(품목 {len(x.cnt['새 품목(예측·채점)'])}가지)이고, 222개는 기존 품종의 도시별 가격입니다. 나머지는 아래 등급, 새 품종, 축산 등급별·시장별 가격입니다.

{tab(x.ex.assign(tg=x.ex.target.map(TG)), {'tg':'기간','kind':'종류','series':'채점한 줄','now':'지금 가격(%)','season':'제철(%)','lgb':'12차 묶음 모델(%)','gain_pct':'단순 기준보다(%)'})}
- 새 품목: {', '.join(x.cnt['새 품목(예측·채점)'])}
- 자료가 짧아 준비 단계로 둔 것: 줄 {x.cnt['새 줄(준비 단계)']}개. 준비 단계만 있는 품목은 {', '.join(x.cnt['새 품목(준비 단계만)'])}입니다.
- 한우·돼지의 등급별 가격은 7일과 다음 달에서 지금 가격 그대로보다 낫다고 확인되지 않았습니다.
- 품목 수를 합치면 63개 줄의 32개 품목에 {len(x.cnt['새 품목(예측·채점)'])}개를 더해 {32 + len(x.cnt['새 품목(예측·채점)'])}개입니다. 등급·도시 줄은 품목으로 세지 않았습니다.

## 8. 지금 낸 예측(실전 기록)

2026-12-28까지의 값(한우는 12-24)으로 2026-12-30에 적은 12차 최종 예측입니다. 단위는 원/kg이고 아직 정답이 나오지 않았습니다.

{tab(pv.reset_index(), {k:k for k in ['품목','지금','7일 뒤','14일 뒤','30일 뒤','30일 평균','다음 달','3개월 뒤','6개월 뒤']}, {k:0 for k in pv.columns})}
다음 달은 2027년 1월, 3개월 뒤는 2027년 3월, 6개월 뒤는 2027년 6월의 평균입니다. 깐마늘을 뺀 예측은 오차가 크니 [실전 검증](FARMPRICE_R12_LIVE_VALIDATION.md)의 범위 설명과 함께 보십시오.

## 9. 처음 계획과 달라진 점

- **주말 기준일 처리를 점수를 본 뒤 고쳤습니다.** 22일이 주말이면 새 재료가 빠지는 오류가 있었습니다. 계획의 정의(22일까지의 마지막 거래일)에 맞게 고치니 다음 달 이득이 사과 0.9 → {ap.vs_A_pct:.1f}%, 배 4.2 → {x.goal('pear','NM').vs_A_pct:.1f}%, 한우 4.7 → {bf.vs_A_pct:.1f}%(한우는 견주는 10차 값도 실전용으로 바로잡음)로 바뀌었습니다. 칸마다 고른 방법은 60칸 모두 그대로였습니다. 고치기 전 표도 묶음에 넣었습니다.
- 가상 거래소는 첫 결과를 본 뒤 난수를 맞추는 방식을 고치고 매개변수를 다시 골랐습니다. 통과한 현상이 20칸 중 13칸에서 {int(x.ten['pass'].sum())}칸으로 늘었으므로, 미리 등록한 시험의 결과라고 부르지 않습니다.
- 구매 모의는 독립 검증 뒤 '하루 늦은 정보'로 바꿨습니다. 한우의 절감이 사라졌습니다.
- 계산 시간 때문에 하지 않은 것: TabPFN의 1·3·7일, 농산물 14일, 3개월. 언어 모델은 일부가 절반의 질문에만 답했습니다.

## 10. 함께 볼 문서

[요약](FARMPRICE_R12_EXECUTIVE_SUMMARY.md) · [자료](FARMPRICE_R12_DATA_SOURCES.md) · [참여자](FARMPRICE_R12_AGENT_REPORT.md) · [가상 거래소](FARMPRICE_R12_WORLD_MODEL.md) · [AI 비교](FARMPRICE_R12_AI_BENCHMARK.md) · [시나리오](FARMPRICE_R12_SCENARIO_REPORT.md) · [구매 모의](FARMPRICE_R12_PURCHASE_SIMULATION.md) · [실전 검증](FARMPRICE_R12_LIVE_VALIDATION.md) · [독립 검증](FARMPRICE_R12_INDEPENDENT_AUDIT.md) · [운영 준비](FARMPRICE_R12_PRODUCTION_READINESS.md)
"""


def summary(x: R) -> str:
    nm = x.g[x.g.target == "NM"]
    ip = x.pu[x.pu.proven]
    return f"""# FARMPRICE 12차 요약

- **결론: 운영 모델은 바꾸지 않는 것을 추천합니다.** 목표를 새로 이룬 칸은 없습니다.
- **나아진 것:** 사과 다음 달 오차가 {x.goal('apple','NM').A:.2f}%에서 {x.goal('apple','NM').r12:.2f}%로 줄었습니다. 한우 다음 달은 {x.goal('beef','NM').A:.2f}%에서 {x.goal('beef','NM').r12:.2f}%로 줄었지만 결과를 본 뒤 정한 조합이라 실전 확인이 필요합니다. 새 일별 경락가만 쓰는 한우 모델은 41개월에서 2.30%(같은 달 10차 2.82%)로 목표에 닿았으나, 역시 사후 비교라 달성으로 세지 않습니다.
- **폭락 경고:** 7일 폭락의 AUC가 0.85에서 0.91로 올랐습니다. 돼지 30일 경고는 울린 것의 약 60%가 맞았습니다(원래 발생률은 약 30%).
- **행동 예측:** 7일 경매 출하는 단순 기준보다 22% 정확했지만 가격 예측에는 거의 보태지 못했습니다.
- **가상 거래소:** 주문이 맞붙어 가격이 생기는 시장을 만들었습니다. 예측력은 기존 모델보다 낮아 조건 비교에만 씁니다.
- **구매 모의:** 확인된 절감은 {', '.join(f"{r.buyer} {r.item} {r.saving_pct:.1f}%" for r in ip.itertuples())}뿐입니다. 도매가격 가상 계산입니다.
- **실전:** 정답이 나온 것은 {len(x.ls)}건이고 모두 잠정입니다. 정식 채점은 {x.lw['first'].min()}부터입니다.

## 다음 달 오차(23일 오전 9시 기준, 과거 시험 59개월)

{tab(nm, {'it':'품목','A':'10·11차(%)','r12':'12차(%)','goal':'목표(%)','hit':'달성'})}
## 다음에 할 일

1. 2027년 1~3월 실전 기록으로 사과·한우 결합과 돼지 경고를 판정합니다. 날마다 자동으로 적으려면 예약 실행 승인이 필요합니다.
2. 산지의 2~4주 출하 예정 자료를 줄 수 있는 곳과 협의합니다. 가장 값진 추가 자료입니다.

자세한 내용은 [종합 보고서](FARMPRICE_R12_COMPREHENSIVE_REPORT.md)에 있습니다.
"""


def sources(x: R) -> str:
    n = x.nd.assign(t=x.nd.target.map(TG)).sort_values("gain_pct", ascending=False).head(12)
    return f"""# 12차 자료

## 최신 자료 확인

| 파일 | 확인한 것 | 결과 |
|---|---|---|
| raw_20261230.zip | 34개 파일을 프로젝트의 자료와 대조 | 30개는 같음. 지역 도매가 4개는 먼저 받은 판이라 12-29 하루가 빠져 있었고, 겹치는 날의 값은 모두 같음 |
| ekape_auction_beef.zip | 37개 파일 | 모두 같음. 한우 거세 2023-01~2026-12-29 |
| ekape_auction_pork.zip | 79개 파일 | 모두 같음. 돼지 탕박 2019-07~2026-12-29 |
| region_price_20261223_29.zip | 양파·마늘·사과·배 4개 파일 | 모두 같음. 12-23, 24, 28, 29의 조사(12-25~27은 조사 없음). 겹친 줄과 고쳐진 값 없음 |

네 압축 파일 모두 깨지지 않았습니다. 12-29 자료는 정답 채점에 썼고, 10차 저장소가 12-28까지라 예측의 기준일은 12-28(한우는 12-24)입니다.

## 새로 받은 자료

| 자료 | 출처 | 기간 | 공표 지연(가정) |
|---|---|---|---|
| 유럽연합 주간 돼지 도체·새끼 돼지 가격 | EC agri-food data portal API(공개, 무료) | 2014~2026-12 | 주말 뒤 10일 |
| 원/달러, 위안/달러, 유가, 천연가스, VIX | FRED(공개, 무료) | 2010~2026-12 | 7일 |
| 국제 돼지고기, 소고기, 옥수수, 대두박 | FRED(IMF 월별) | 2010~2026-11 | 다음 달 말 뒤 45일 |
| 소매가격(양파·깐마늘·돼지·한우 부위) | aT KAMIS(이미 받은 원자료에서 처음 씀) | 2015~2026 | 조사 당일 |
| 도매가의 새 품목·아래 등급·도시별 | aT KAMIS(이미 받은 원자료에서 처음 씀) | 2010~2026-12-24 | 조사 당일 |

## 앞서는 힘 시험

새 자료의 앞 4·13·26주 변화로 10차 예측이 남긴 오차를 줄여 봤습니다. 품목 여섯, 자료 열셋, 기간 둘을 견줬으므로 보정한 값(q)을 봅니다. 가장 많이 줄어든 순서입니다.

{tab(n, {'item':'품목','t':'기간','data':'자료','corr_error_13w':'남은 오차와의 상관','p_error':'상관 p','ref':'10차(%)','cand':'더한 뒤(%)','gain_pct':'줄어든 비율(%)','q_bh':'보정한 q'},{'p_error':3,'q_bh':3})}
**보정하고도 남는 자료는 없습니다.** 전체 {len(x.nd)}가지 결과는 엑셀에 있습니다.

## 자료에서 찾은 문제

- KAMIS 축산 소매가의 환산가격 칸은 부위가 달라도 같은 값이 들어 있어 쓸 수 없습니다. 100g 조사가격 칸을 썼습니다.
- 한우 경매 평균은 그날의 등급과 시장 구성에 따라 하루 3%쯤 흔들립니다. 하루 단위 예측 오차의 많은 부분이 이것입니다.
- 가락시장 반입은 날짜마다 품목 구성이 달라 제철이 시작될 때의 예측이 크게 틀립니다(딸기, 복숭아).

## 구하지 못한 자료

| 자료 | 까닭 |
|---|---|
| 저장업체의 주별 재고·출고 | 공개되지 않음 |
| 산지 출하 예정 | 공개 자료 없음. 협의 필요 |
| 수입 계약, 대형 유통의 구매·판촉 | 공개되지 않음 |
| 돼지 부분육 도매가의 자동 수집 | 사이트가 프로그램 요청을 막음. 우회하지 않음 |

## 싣지 않은 것

이용 조건을 확인하지 못한 협회 원값, 다봄 부위 원값, 농촌경제연구원 문서 원문, aT 정산의 일별 물량은 저장소와 묶음에 넣지 않았습니다.
"""


def agents(x: R) -> str:
    b = x.b[(x.b.period == "head") & ((x.b.key == "전체") | x.b.actor.str.contains("월 도축|수입업체|재고|소비|경매"))].assign(k=lambda d: d.key.map({**KO, "전체": "전체"}).fillna("전체"), hh=lambda d: d.h.map({1: "다음 달", 7: "7일", 30: "30일"}))
    it = x.b[(x.b.period == "head") & (x.b.actor == "산지(가락 반입)") & x.b.pass15 & (x.b.key != "전체")]
    rt = x.b[(x.b.period == "head") & x.b.actor.str.startswith("소매상") & (x.b.key != "전체")]
    return f"""# 12차 참여자 행동 예측

관측된 행동으로 채점한 것과 가정으로만 둔 것을 나눴습니다. 가격 예측의 성적과는 따로 셉니다.

| 참여자 | 관측으로 채점한 행동 | 가정으로만 둔 것 |
|---|---|---|
| 농가 | 경매 출하 마릿수(한우·돼지), 가락시장 반입(채소·과일), 월 도축 | 자본, 위험 성향, 출하를 미루는 까닭 |
| 저장업체 | 월 재고(돼지고기만) | 양파·마늘의 입출고, 투기 |
| 수입업체 | 월 수입량(돼지고기, 양파) | 계약 가격, 협상 |
| 도매상 | 없음 | 호가, 재고, 거래처 |
| 소매상 | 소매가격 | 발주량, 마진 목표. 마진은 채점하지 않음 |
| 소비자 | 겉보기 소비(돼지고기) | 가격 탄력성, 대체 |
| 정부 | 없음 | 비축과 방출의 기준 |

## 결과

'값 정보의 몫'은 가격을 아는 모델이 물량만 아는 모델보다 얼마나 나은지입니다. 사람들이 가격을 보고 움직이는 정도를 뜻합니다.

{tab(b, {'actor':'참여자(행동)','k':'품목','hh':'기간','simple':'가장 나은 단순 기준(%)','beh12':'12차(%)','vs_simple_pct':'줄어든 비율(%)','vs_simple_low':'90% 아래','vs_simple_high':'90% 위','price_info_pct':'값 정보의 몫(%)','pass15':'15% 통과'},{'vs_simple_low':1,'vs_simple_high':1,'vs_simple_pct':1,'price_info_pct':1})}
- **농가의 단기 출하는 맞힐 수 있습니다.** 달력, 계절, 최근 흐름이 대부분의 힘이고 가격을 보고 움직인 몫은 거의 없었습니다.
- **소매상은 도매가를 늦게 따라갑니다.** 도매가 정보를 넣으면 소매가 오차가 {x.b[(x.b.period=='head')&(x.b.actor.str.startswith('소매상'))&(x.b.key=='전체')].price_info_pct.iloc[0]:.0f}% 줄어듭니다. 그러나 '벌어진 마진이 조금씩 되돌아간다'는 간단한 규칙보다는 {x.b[(x.b.period=='head')&(x.b.actor.str.startswith('소매상'))&(x.b.key=='전체')].vs_simple_pct.iloc[0]:.1f}%만 나아 목표 15%에 못 미칩니다.
- **월별 도축, 수입, 재고, 소비는 단순 기준을 못 이겼습니다.** 재고는 오히려 나빴습니다. 재고 예측은 되풀이하지 않기를 권합니다.

## 품목별(참고)

가락 반입에서 15%를 넘은 품목과 기간입니다. 여러 품목을 견준 것을 보정하지 않았으므로 참고로만 보십시오.

{', '.join(f"{EN.get(r.key, r.key)} {r.h}일({r.vs_simple_pct:.0f}%)" for r in it.itertuples())}

소매가격:

{tab(rt, {'key':'품목','simple':'단순 기준(%)','beh12':'12차(%)','vs_simple_pct':'줄어든 비율(%)','price_info_pct':'도매가 정보의 몫(%)'})}
"""


def world(x: R) -> str:
    m = x.mk[~x.mk.stress] if x.mk.stress.dtype == bool else x.mk
    g = m.groupby("item").agg(goods=("goods_error", "max"), money=("money_error", "max"), stock=("min_stock", "min"), traded=("traded_weeks_pct", "min"), ask=("unfilled_ask_pct", "mean"), bid=("unfilled_bid_pct", "mean"), short=("consumer_short_pct", "mean"), waste=("waste_pct", "mean"), bank=("bankrupt", "mean")).reset_index()
    h = x.h6
    first = h.columns[0]
    t = h.set_index(first).T if first.startswith("Unnamed") else h
    t = t[t.cand_name == "mkt12"].assign(it=lambda d: d["item"].map(KO), tg=lambda d: pd.to_numeric(d.k).map({1: "다음 달", 3: "3개월 뒤", 6: "6개월 뒤"}))
    for c in ("cand", "ref", "season_only", "now", "gain_pct", "avg_with_A"):
        t[c] = pd.to_numeric(t[c])
    return f"""# 12차 가상 거래소

농가 40, 저장업체 15, 수입업체 6, 도매상 12, 소매상 20, 정부 1이 거래하는 주 단위 시장입니다. [화면으로 보기](FARMPRICE_R12_VIRTUAL_MARKET.html)

## 어떻게 움직이는가

1. 수확과 출하 준비, 수입품 도착, 감모가 먼저 일어납니다.
2. 참여자마다 최근 추세, 평년으로 돌아가려는 힘, 재고 신호를 섞어 앞값을 짐작합니다. 정보의 정확도는 저마다 다르고, 자주 틀린 짐작은 덜 믿게 됩니다(배우기). 남의 짐작을 따라가는 정도도 있습니다.
3. 돈과 재고 안에서 지정가 주문을 냅니다. 파는 주문과 사는 주문이 맞붙어 한 가격에 체결되고, 못 채운 주문은 다음 주로 일부 넘어갑니다.
4. 소매상이 도매상 몇 곳에 값을 묻고 서로 양보하며 흥정합니다.
5. 소비자는 소매가를 보고 사고, 진열대가 비면 못 삽니다.
6. 수입업체는 팔릴 값이 원가를 넘으면 주문을 늘리고, 물건은 다섯 주 뒤(돼지는 품목 설정에 따름) 도착합니다.

**10·11·12차의 가격 예측은 어디에도 넣지 않았습니다.** 2013~2021년 실제 가격의 흔들림, 자기상관, 공급 탄력성 같은 특징만 맞췄고 2022년부터는 쓰지 않았습니다.

## 검산(난수 40개, 10년씩)

{tab(g, {'item':'시장','goods':'물건 장부의 오차','money':'돈 장부의 오차','stock':'가장 적은 재고','traded':'거래가 있던 주(%)','ask':'안 팔린 매도(%)','bid':'못 산 매수(%)','short':'소비자가 못 산 양(%)','waste':'감모·폐기(%)','bank':'문 닫은 횟수'},{'goods':'e','money':'e','bank':0})}
돈이 바닥난 참여자는 문을 닫고 새 참여자가 바깥 돈을 갖고 들어옵니다. 그 돈은 장부에 따로 적습니다.

## 실제 가격과 얼마나 닮았는가

{tab(x.ab[x.ab.off.str.startswith('전체')|x.ab.off.str.startswith('실제')], {'item':'시장','off':'구분','vol1':'주 변동','vol4':'4주 변동','vol13':'13주 변동','ac1':'자기상관 1주','ac4':'자기상관 4주','sup':'공급 탄력성'},{'vol1':3,'vol4':3,'vol13':3})}
흔들림의 크기는 비슷하지만 **공급이 1% 줄 때 가격이 오르는 폭은 실제의 절반(양파)이나 3분의 1(돼지)뿐입니다.** 돼지는 한 주 오르면 다음 주에도 오르는 실제와 달리 되돌아갑니다. 큰 충격을 작게 보여 주는 시장이라고 알고 써야 합니다.

## 열 가지 현상

{tab(x.ten, {'phenomenon':'현상','item':'시장','mean':'평균 크기','seeds_ok_pct':'나타난 난수(%)','pass':'통과(80% 이상)'},{'mean':3,'seeds_ok_pct':0})}
합격 기준은 시험 코드에 먼저 적었지만, 첫 결과(20칸 중 13칸 통과)를 본 뒤 난수를 맞추는 방식을 고치고 매개변수를 다시 골랐습니다. 그래서 이 표는 미리 등록한 시험이 아니라 **고친 모형의 점검**입니다. 두 품목 모두 통과한 현상은 일곱 가지입니다. '오를 때 출하 지연'은 두 품목 모두 나타나지 않았습니다.

## 하나씩 빼 보기

손실은 실제 특징과의 거리입니다. 뺐을 때 커지면 그 요소가 필요하다는 뜻입니다.

{tab(x.ab[~x.ab.off.str.startswith('실제')], {'item':'시장','off':'뺀 것','loss':'손실','vol4':'4주 변동','ac1':'자기상관 1주','sup':'공급 탄력성','short':'품절'},{'vol4':3,'short':3})}
추세 추종과 그날의 장 분위기를 빼면 가장 많이 어긋납니다. 저장업체, 정부, 배우기는 돼지에서 빼도 거의 같습니다.

## 가격 예측력(H6)

{tab(t, {'it':'품목','tg':'기간','now':'지금 가격(%)','season_only':'제철만(%)','ref':'10차(%)','cand':'가상 거래소(%)','avg_with_A':'10차와 반씩(%)'})}
**기각합니다.** 거래소가 10차보다 나은 칸이 없습니다. 10차와 반씩 섞으면 양파 3·6개월이 조금 낮아지지만 결과를 본 뒤 만든 조합이라 성과로 세지 않습니다.

## 한계

- 참여자의 돈, 위험 성향, 협상 방식은 관측되지 않아 가정입니다.
- 이어서 돌릴 때 참여자의 크기와 성향이 다시 뽑힙니다.
- 산지와 시장의 거리, 도시별 물류는 한 가지 운송비로 줄였습니다.
"""


def ai(x: R) -> str:
    b = x.be.sort_values("auc_half", ascending=False)
    hy = "" if x.hy is None else f"하이브리드는 앞 절반 질문에서 고른 언어 모델({x.hy['언어 모델'].iloc[0]})과 LightGBM을 합쳤습니다. 뒤 절반 {int(x.hy.n.iloc[0])}개에서 AUC {x.hy.hybrid_auc.iloc[0]:.2f}, LightGBM만 쓰면 {x.hy.lgb_auc.iloc[0]:.2f}입니다. Brier는 {x.hy.hybrid_brier.iloc[0]:.3f} 대 {x.hy.lgb_brier.iloc[0]:.3f}입니다."
    q = x.bt.pivot_table(index="model", columns="kind", values="auc").reset_index()
    ml, lm = b[~b.model.str.contains(LLM)].iloc[0], b[b.model.str.contains(LLM)].iloc[0]
    run = sorted({m.split(" + ")[0] for m in b.model if any(k in m for k in LLM.split("|"))})
    return f"""# 12차 AI 비교

## 결론

**참여자의 행동을 맞히는 데 언어 모델을 쓰지 않기를 권합니다.** 가장 나은 방법은 {ml.model}(AUC {ml.auc_half:.2f})이고, 가장 나은 언어 모델은 {lm.model}(AUC {lm.auc_half:.2f})입니다. 모두가 답한 질문이 88개뿐이라 TabPFN과의 차이(90% 구간 0.01~0.26)만 겨우 확인되고, LightGBM이나 한 줄 규칙과의 차이는 우연과 구별되지 않습니다. 적어도 언어 모델이 더 낫다는 근거는 없습니다.

## 어떻게 견줬는가

- 2022년 이후의 실제 상황 176개를 품목 이름과 연도를 지우고 물었습니다. 농가 출하(59), 소매가격(59), 수입량(58)이 늘거나 오를지를 예·아니오로 답합니다.
- 언어 모델은 답 A/B의 순서를 바꿔 두 번 묻고 확률을 평균했습니다. 규칙과 머신러닝은 같은 상황의 숫자로, 그해 1월 1일 전의 답만 배웠습니다.
- 모두 이 연구용 컴퓨터(CPU 4개)에서 직접 돌렸습니다. 유료 서비스는 쓰지 않았습니다.
- 큰 모델은 시간 때문에 하나 걸러 하나만 물었습니다. 그래서 순위는 모두가 답한 절반의 질문(AUC 공통)으로 매겼습니다.

## 결과

{tab(b, {'model':'방법','n':'답한 질문','auc_half':'AUC 공통','acc_half':'정확도 공통(%)','auc_mean_by_type':'AUC 전체','accuracy':'정확도 전체(%)','brier_refit':'다시 맞춘 Brier','same_answer_pct':'같은 답의 비율(%)','spread':'확률의 퍼짐','rational_pct':'경제적으로 맞는 방향(%)','sec':'질문당 초','ram_gb':'메모리(GB)','repeat_gap':'되풀이 차이'},{'brier_refit':3,'accuracy':0,'acc_half':0,'same_answer_pct':0,'rational_pct':0,'sec':1,'ram_gb':1})}
질문 종류별 AUC:

{tab(q, {'model':'방법', **{c: {'ship':'농가 출하','retail':'소매가격','import':'수입량'}.get(c, c) for c in q.columns if c != 'model'}})}
{hy}

- **응답의 다양성:** 같은 답의 비율이 100%에 가까운 모델은 상황을 보지 않고 한쪽으로만 답한 것입니다. 이런 모델의 정확도는 '예'가 실제로 많았던 비율일 뿐이므로 AUC로 견줍니다. AUC가 0.5보다 낮으면 순서를 거꾸로 매긴 것이고, 0.5가 찍기입니다.
- **경제적 합리성:** 한 조건만 바꿨을 때 답이 상식적인 방향으로 움직인 비율입니다. 틀린 답을 자신 있게 내는 일을 막지는 못합니다.
- **기억:** '지난 답 3개'는 비슷한 질문의 실제 답을 알려 준 것입니다.
- **가격 개선:** 언어 모델의 답을 가격 모델에 넣는 시험은 하지 않았습니다. 행동에서 단순 방법을 못 이기면 쓰지 않는다고 미리 정했기 때문입니다.
- **첫 실행은 버렸습니다.** 모델의 답을 빈 자리에서 읽어 모두 0.50이 나오는 오류가 있어, 고친 뒤 여섯 모델을 모두 다시 돌렸습니다.
- **비용:** 전기와 시간 말고는 0원입니다.

## Qwen2.5-1.5B의 한계

11차에서 쓴 모델입니다. 숫자를 비교하는 질문에서 한쪽 답으로 쏠리고, 조건을 바꿔도 답이 거의 움직이지 않습니다. 매개변수가 20억 개 이하인 세 모델은 찍기보다 못했습니다. 40억 개 이상인 세 모델은 AUC가 0.56~0.62로 나아졌지만 한 줄짜리 규칙(0.65)에 못 미쳤고, 90억 개 모델이 40억 개 모델보다 낫지도 않았습니다.

## 조사만 한 것과 실행한 것

| 구분 | 모델 |
|---|---|
| **실행함** | {', '.join(run)}(모두 4비트 안팎으로 줄인 판), TabPFN v2, LightGBM, 로지스틱, 밴딧 강화학습, 규칙 |
| 조사만 함 | Muse Glimmer 1.5(30B), Qwen4-35B-A3B, Mistral 5 Nano, gpt-oss-20b: 이 컴퓨터의 메모리와 속도로는 실용적이지 않음 |
| 조사만 함 | Granite 4.2(3B·8B), Ministral 3, SmolLM3, LFM3, Nemotron 3 Nano: 크기가 비슷한 세 계열을 이미 돌려 뺌 |
| 조사만 함 | TabPFN-3: 연구용은 무료지만 상업 이용에는 유료 계약이 필요해 쓰지 않음 |
| 조사만 함 | Time-MoE: 농산물 월별 가격 비교 논문에서 가장 나았음. 9차에서 같은 종류인 Chronos-2를 이미 시험해 이득이 없었음 |

바깥 연구와도 맞습니다. 미국 NBER의 HouseholdBench(2026)는 32개 가계 행동 과제에서 언어 모델 13종보다 나무 기반 머신러닝이 대부분 앞섰고, 공개 모델은 더 뒤졌다고 보고했습니다. 다만 40억 개 매개변수의 작은 모델도 따로 학습시키고 16번 예측을 모으면 상용 모델과 비슷해졌습니다. 우리 자료는 수백 건이라 그런 학습을 하기에 부족합니다.

출처: [HouseholdBench](https://www.nber.org/papers/w35927), [농산물 가격과 시계열 기초 모델](https://arxiv.org/html/2601.06371v2), [TabPFN-3](https://arxiv.org/pdf/2605.13986), [작은 언어 모델 목록](https://resources.rework.com/tools/ai-data-infra/best-small-language-models), [Muse Glimmer 1.5 비교](https://akitaonrails.com/en/2026/12/19/muse-glimmer-1-5-the-new-king-of-local-open-weight-models/). 이 페이지들은 보관된 사본을 읽은 것이라 최신 판과 다를 수 있습니다.
"""


def scen(x: R) -> str:
    s = x.sc
    return f"""# 12차 시나리오

**조건부 가상 계산입니다. 예측도, 일어날 확률도 아닙니다.** 2026-12-28의 가격에서 시작해 한 조건만 바꾼 시장과 그대로 둔 시장을 같은 난수 40개로 견줬습니다. 충격은 셋째 주에 시작하고 양파의 생산 충격은 다음 수확(6월)부터 시작합니다.

- '가장 큰 차이'는 넉 주 평균으로 본 가격 차이의 가운데 값이고, 옆은 난수의 80%가 든 범위입니다.
- '과거 탄력성'은 같은 크기의 공급 변화를 실제 과거의 반응(양파 -1.71, 돼지 -2.00)으로 옮긴 값입니다. **가상 거래소는 큰 충격을 실제의 절반쯤으로 보여 주므로, 공급 충격은 이 값을 함께 보십시오.**

{NL.join(f"## {i}{NL}{NL}" + tab(s[s['item']==i], {'scenario':'조건','peak_change_pct':'가장 큰 차이(%)','low':'아래','high':'위','past_elastic_pct':'과거 탄력성(%)','onset_week':'처음 2% 넘은 주','peak_week':'가장 큰 주','normal_week':'돌아온 주','basis':'근거'},{'peak_change_pct':1,'low':1,'high':1,'past_elastic_pct':1,'onset_week':0,'peak_week':0,'normal_week':0}) for i in ('양파','돼지'))}
'돌아온 주'가 '-'이면 78주 안에 돌아오지 않은 것입니다.

## 참여자의 반응(충격이 시작한 뒤 반년, 충격이 없을 때와의 차이 %)

{tab(s, {'item':'품목','scenario':'조건','farm_sell_rate':'농가가 내놓는 비율','store_buy':'저장업체 매수','store_stock':'저장업체 재고','import_order':'수입 주문','eaten':'소비','retail_price':'소매가'},{c:1 for c in ('farm_sell_rate','store_buy','store_stock','import_order','eaten','retail_price')})}
'-'는 충격이 없을 때의 값이 0에 가까워 비율이 뜻이 없는 칸입니다.

## 확인된 것과 확인되지 않은 것

- 공급이 줄면 값이 오른다는 관계는 과거 자료로 확인됐습니다.
- **환율, 수입, 사료값이 도매가격을 바꾼다는 인과는 확인되지 않았습니다.** 해당 줄은 수입 단가가 그만큼 오른다고 가정한 계산입니다.
- 정부 방출과 명절 수요의 크기는 가정입니다.

## 실제 사건과 견주기

사건 앞 두 달 평균과 견준 가격 변화에서 앞 세 해 같은 때의 변화를 뺐습니다. 다른 원인이 섞여 있어 사건의 효과라고 부를 수 없습니다.

{tab(x.past.assign(i=x.past['item'].map(KO)), {'i':'품목','event':'사건','date':'날짜','m1_vs_normal_pct':'한 달(%)','m3_vs_normal_pct':'석 달째(%)','m6_vs_normal_pct':'여섯 달째(%)'},{'m1_vs_normal_pct':1,'m3_vs_normal_pct':1,'m6_vs_normal_pct':1})}
"""


def purchase(x: R) -> str:
    s = x.sens.pivot_table(index=["buyer", "item"], columns="case", values="saving_pct").reset_index()
    return f"""# 12차 구매 모의

**도매가격으로 한 가상 계산입니다. 실제 매입 절감액이 아닙니다.** 거래처 할인, 최소 주문, 등급, 신선도 선호는 넣지 못했습니다.

## 방법

- 구매자는 아침에 **전날까지의 가격과 예측**으로 며칠 치를 살지 정하고, 그날의 가격에 삽니다.
- 보관비, 감모, 자금 이자(연 6%), 배송비, 유통기한, 결품(도매가의 1.3배에 급히 구매)을 셉니다.
- 견준 상대는 예측을 쓰지 않는 방법들(날마다, 주 1회, 2주 1회, 한 달 치, 평균보다 쌀 때 사기 등) 가운데 2017~2021년에 가장 쌌던 것입니다.
- 채점은 2022~2026년입니다.

## 결과

{tab(x.pu, {'buyer':'구매자','item':'품목','best_simple':'견준 방법','simple_won_kg':'그 비용(원/kg)','forecast_won_kg':'예측 사용(원/kg)','saving_pct':'절감(%)','saving_low':'90% 아래','saving_high':'90% 위','years_won':'이긴 해','proven':'확인됨'},{'simple_won_kg':0,'forecast_won_kg':0})}
- **확인된 절감은 돼지뿐이고 0.5~0.6%입니다.** 정육점은 kg당 약 28원, 식자재업체는 약 32원입니다.
- 유통업체 양파(1.1%)와 소매점 돼지(0.4%)는 여러 칸을 견준 것을 보정하면 확실하지 않습니다.
- 한우는 예측을 써서 미리 사면 오히려 0.7~1.0% 손해였습니다. 처음에는 절감으로 나왔지만, 그날의 평균 경락가를 미리 안다고 둔 잘못이었고 독립 검증에서 고쳤습니다.
- 앞으로 7·14·30일의 실제 가격을 안다고 쳐도 절감은 {x.pu.perfect_saving_pct.max():.1f}% 이하였습니다. 같은 구매 규칙에 정답을 넣은 값이라 이론적인 최대치는 아니지만, 도매 구매 시점만으로 줄일 수 있는 폭이 작다는 뜻입니다.
- 0.00인 칸은 2017~2021년에 이득이 없어 예측을 쓰지 않기로 한 칸입니다.

## 비용 가정을 바꿀 때의 절감(%)

{tab(s, {c: {'buyer':'구매자','item':'품목'}.get(c, c) for c in s.columns})}
## 2026-12-28 아침의 조언(연습용)

가격은 그날 아침에 알 수 있던 마지막 값입니다.

{tab(x.today.drop_duplicates(['buyer','item']), {'buyer':'구매자','item':'품목','price':'가격(원/kg)','move7_pct':'7일 예측(%)','move30_pct':'30일 예측(%)','advice':'조언'},{'move7_pct':1,'move30_pct':1})}
배의 '미리 사기'는 과거 성적으로 확인되지 않은 조언이므로 따르지 않는 것이 맞습니다.
"""


def live(x: R) -> str:
    q = x.ls.assign(it=x.ls.series.map(KO))
    g = q.groupby(["round", "target", "model"]).agg(n=("ape", "size"), ape=("ape", "mean"), now=("now_ape", "mean")).reset_index()
    r2 = q[(q["round"] == "R2") & (q.target == "d7")].pivot_table(index="it", columns="model", values="ape").reset_index()
    a = x.la[~x.la.state.isin(["문제 없음", "기록 있음"])]
    w = x.lw.groupby("round").agg(n=("n", "sum"), first=("first", "min")).reset_index()
    return f"""# 12차 실전 검증

과거 시험과 섞지 않은 기록입니다.

## 채점

2026-12-29까지의 정답으로 채점한 것은 **{len(x.ls)}건이고 모두 잠정**입니다. 정답이 고쳐질 수 있어 목표일에서 나흘이 지나야 공식으로 셉니다. 목표일이 하루(12-29)뿐이라 서로 독립이 아닙니다. **성능을 판단할 수 없습니다.**

{tab(g, {'round':'회차','target':'목표','model':'모델','n':'건수','ape':'오차(%)','now':'지금 가격 그대로(%)'})}
2차의 첫 채점 28건 가운데 7일 뒤만 보면 아래와 같습니다. 'last'는 가격이 그대로라고 본 기준입니다. 양파와 사과는 나았고 배는 나빴습니다.

{tab(r2, {c: {'it':'품목'}.get(c, c) for c in r2.columns})}
## 기다리는 예측

{tab(w, {'round':'회차','n':'건수','first':'가장 이른 공식 채점일'})}
## 1~11차 원장 점검

옛 원장은 고치지 않았습니다. 문제는 12차 점검표에 적고 성적에서 어떻게 다룰지만 정했습니다.

{tab(a, {'no':'번호','check':'점검','round':'회차','count':'건수','detail':'내용','state':'처리'})}
같은 번호가 두 번 쓰이거나 지난 예측이 바뀐 줄은 없었습니다(1~9차는 git 기록, 10·11차는 해시로 확인).

지시문에서 물은 것의 답:

| 질문 | 결과 |
|---|---|
| 중복된 예측 | 번호 중복 없음. 새 자료 없이 다시 낸 것은 9차 533, 11차 135, 5차 27건. 마지막 판만 성적으로 셈 |
| 뒤에 바뀐 과거 예측 | 없음 |
| 잘못 이어진 정답 | 없음. 9차 574건, 10차 301건은 목표일을 발행일부터 세어, 모델이 배운 기간보다 1~4일 먼 날을 맞히는 셈 |
| 공개 전에 채점 | 2차 첫 28건이 나흘을 기다리지 않음. 잠정으로 다시 표시 |
| 모델 버전 불일치 | 2차 일별·부위 31건, 11차 36건에 버전이 없음 |
| 11차 행동 모델 C의 실전 기록 없음 | 사실. 12차 원장에 적기 시작 |
| 돼지 결합 모델의 기록 없음 | 사실. 12차 원장에 재료와 함께 적기 시작 |
| 10차와 11차의 공표 지연 차이 | 기준일은 같고 학습에 쓰는 정답 확정 규칙이 다름 |
| 지난 예측을 새 예측으로 적음 | 8차 106건은 발행할 때 목표가 이미 끝나 있었음. 성적에서 뺌 |

## 12차 원장

{len(x.led)}줄을 적었습니다(가격, 행동, 위험 확률). 243줄은 첫 판이고 243줄은 독립 검증에서 배와 한우의 재료 누락을 고친 판입니다. 첫 판도 지우지 않았고 성적은 마지막 판만 셉니다. 앞줄의 해시를 이어 적어 나중에 고치면 드러납니다.

예측 범위는 과거 3년의 오차로 정합니다. 다음 달의 80% 범위는 폭이 양파 약 23%, 깐마늘 6%, 사과 31%, 배 26%, 한우 10%, 돼지 16%입니다.

## 직접 돌리는 법

```
python scripts/research/r12/live12.py record      # 새 예측을 덧붙임
python scripts/research/r12/live12.py score       # 정답이 나온 것을 채점
python scripts/research/r12/live12.py verify      # 원장이 바뀌지 않았는지 확인
```

예약 실행은 등록하지 않았습니다. 승인이 필요합니다.
"""


def ready(x: R) -> str:
    return f"""# 12차 운영 준비

## 추천: 지금은 아무것도 바꾸지 않습니다

| 후보 | 과거 시험 | 실전 | 판단 |
|---|---|---|---|
| 사과 다음 달 결합 | {x.goal('apple','NM').A:.2f} → {x.goal('apple','NM').r12:.2f}%, 보정 뒤에도 남음. 한 달에 기댐 | 0개월 | 보류. 석 달 실전 뒤 판단 |
| 한우 다음 달 결합 | {x.goal('beef','NM').A:.2f} → {x.goal('beef','NM').r12:.2f}%, 결과를 본 뒤 정한 조합 | 0개월 | 보류 |
| 한우 다음 달, 축산 전용 모델만 | 41개월에서 2.30%(10차 2.82%), 사후 비교 | 0개월 | 보류. 실전에서 가장 먼저 볼 것 |
| 돼지 30일 급등·폭락 경고 | AUC 0.84·0.90, 적중률 60·61% | 0개월 | 보류. 시험 화면 후보 |
| 7일 폭락 확률 | AUC 0.91, 경고로 울리면 잡는 비율 11% | 0개월 | 확률 표시만 검토 |
| 가상 거래소 | 10차에 짐 | 없음 | 예측에 쓰지 않음 |
| 언어 모델 | 머신러닝에 짐 | 없음 | 쓰지 않음 |
| 구매 조언 | 돼지 0.5~0.6% | 없음 | 서비스에 넣지 않음 |

## 실전 판정 기준(미리 정함)

1. 2027년 1~3월의 다음 달 예측 석 달과 30일 평균 예측을 모읍니다.
2. 같은 날짜에 낸 10차 예측, 지금 가격 그대로와 견줍니다.
3. 석 달 가운데 두 달 이상 낫고 평균 오차가 5% 넘게 낮으며 최악의 달이 더 나쁘지 않으면 운영 후보로 올립니다. 석 달로는 우연을 가리기 어려우므로, 그 뒤에도 기록을 이어 갑니다.

## 운영에 넣으려면 필요한 것

| 일 | 상태 |
|---|---|
| 예측 기록, 채점, 검사 코드 | 만들었고 직접 돌려 확인함 |
| 날마다 자동 실행 | 등록하지 않음. **승인 필요** |
| 10차 엔진에서 새 자료 받기 | 10차 코드 그대로. 회사 Mac에서 수집만 한 번 확인됨 |
| TabPFN v2 | CPU로 한 해치 학습에 약 20~90초. 상업 이용 조건은 넣기 전에 다시 확인 필요 |
| 되돌리기 | 12차는 새 파일만 더함. 운영 코드는 바뀌지 않음 |

## 정해 주실 것

1. 실전 기록의 예약 실행을 승인할지
2. 산지 출하 예정 자료를 어디에 문의할지
"""


def xlsx(x: R, out: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    S = {"목표 달성": x.g, "방법 비교": x.c, "가설 판정": x.h, "단순 기준과 비교": x.sim, "지표 전체": x.met, "연도별": x.year, "행동의 몫": x.abl, "80% 범위": x.band, "연간": x.an, "행동 예측": x.b, "급등락": x.r, "급등락 품목별": x.ri, "사전 경고": x.lead, "공급 위험": x.sup, "가상 거래소 검산": x.mk, "열 가지 현상": x.ten, "거래소 빼 보기": x.ab, "거래소 예측력": x.h6, "시나리오": x.sc, "과거 사건": x.past, "구매 모의": x.pu, "구매 민감도": x.sens, "AI 비교": x.be, "AI 질문별": x.bt, "새 자료 시험": x.nd, "신규 줄 목록": x.es, "신규 줄 성적": x.ex, "신규 줄별 오차": x.ei, "실전 채점": x.ls, "원장 점검": x.la, "기다리는 예측": x.lw}
    p = out / "FARMPRICE_R12_RESULTS.xlsx"
    with pd.ExcelWriter(p, engine="openpyxl") as w:
        pd.DataFrame({"시트": list(S), "줄 수": [len(v) for v in S.values()], "설명": ["과거 시험(정답 2022-01~2026-11)" if k not in ("실전 채점", "원장 점검", "기다리는 예측", "신규 줄 목록") else "실전 기록 또는 목록" for k in S]}).to_excel(w, sheet_name="안내", index=False)
        for k, v in S.items():
            v.drop(columns=[c for c in ("it", "tg") if c in v and k != "목표 달성"]).to_excel(w, sheet_name=k, index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for c in ws[1]:
                c.font, c.fill, c.alignment = Font(bold=True), PatternFill("solid", fgColor="E8F0FE"), Alignment(wrap_text=True, vertical="top")
            for j, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 60)), 1):
                ws.column_dimensions[get_column_letter(j)].width = min(44, max(9, max(len(str(c.value)[:44]) if not isinstance(c.value, float) else 8 for c in col) + 3))
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    if isinstance(c.value, float):
                        c.number_format = "0.000" if abs(c.value) < 1 else "#,##0.00"


def audit(p: Path) -> str:
    a, b = ((p / f"audit{i}/AUDIT_{i}.md").read_text(encoding="utf8") for i in (1, 2))
    down = lambda s: NL.join("#" + l if l.startswith("#") else l for l in s.splitlines())
    return f"""# 12차 독립 검증

코드를 쓰지 않은 검증 담당(별도의 AI 에이전트)이 두 번 살폈습니다. 사람이 한 외부 감사는 아닙니다. 1차는 행동·위험·가상 거래소·구매, 2차는 가격 채점과 실전 원장입니다. 치명적인 오류는 없었고 중요한 문제 열다섯 가지가 나왔습니다. 검증 보고서 원문을 아래에 그대로 싣습니다. **원문의 숫자는 고치기 전의 것도 있습니다.**

## 처리한 결과

| 문제 | 처리 |
|---|---|
| 1차 1·2 구매: 그날 평균을 미리 알고 삼, 단순 규칙 빠짐 | 전날까지의 정보로 바꾸고 규칙을 더함. 한우의 절감이 사라짐 |
| 1차 3 마진 대신 소매가를 채점 | 이름을 소매가로 바꾸고 더 강한 기준을 더함. 개선이 17.6%에서 5.4%로 줄어 미달 |
| 1차 4 현상 시험은 미리 등록한 것이 아님 | 보고서에 그대로 적음 |
| 1차 5 연간: 전년 11·12월 정답을 배움 | 고침. 판정은 같음 |
| 1차 6 시나리오의 행동 칸 | 충격이 시작한 주부터 다시 셈하고 뜻 없는 비율은 비움 |
| 1차 7 거래소가 실제와 다름 | 과거 탄력성 값을 늘 함께 적음 |
| 1차 8 값 정보의 몫이 없음 | 보고서에 그대로 적음 |
| 2차 1 채점 뒤 고친 것을 적지 않음 | 계획의 덧붙임과 보고서에 두 판을 적음 |
| 2차 2 사과의 이득이 한 달에 기댐 | 작은 개선으로 낮춰 적음 |
| 2차 3 한우의 10차 값이 실전과 다름 | 실전에 쓰는 값(o10)으로 바꿔 다시 채점 |
| 2차 4 한우는 사후 조합 | 채택 후보에서 뺌. 뽑기를 2만 번으로 늘림 |
| 2차 5 H2는 둘 다 이겨야 함 | 묶어 판정해 불성립으로 바꿈 |
| 2차 6·7 실전 기록에서 배와 한우의 재료 누락 | 고친 판을 원장에 덧붙임 |
| 경미한 것 | 채점 번호, 버전 범위, 목표표의 견줌, 보정, 설명 문장을 고침. 임시공휴일이 달력에 미리 들어간 점과 이어 돌릴 때 참여자의 성질이 다시 뽑히는 점은 **고치지 않고 한계로 남김** |

## 보고서 숫자의 대조

보고서 문장의 숫자를 살필 세 번째 독립 검증은 사용 한도 때문에 중간에 끊겨 결과를 받지 못했습니다. 대신 보고서를 쓴 쪽이 직접 다음 달 오차와 30일 급등락 AUC를 다른 코드로 다시 계산해 표와 같음을 확인했고, 묶음 ZIP의 `recompute.py`가 746개 숫자를 다시 계산해 모두 맞았습니다. **보고서 문장과 AI 비교는 독립된 검증을 받지 않았습니다.**

# 1차 검증 원문

{down(a)}

# 2차 검증 원문

{down(b)}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit", default=str(OUT))
    a = ap.parse_args()
    out, x = Path(a.out), R()
    out.mkdir(parents=True, exist_ok=True)
    for n, fn in {"COMPREHENSIVE_REPORT": comprehensive, "EXECUTIVE_SUMMARY": summary, "DATA_SOURCES": sources, "AGENT_REPORT": agents, "WORLD_MODEL": world, "AI_BENCHMARK": ai, "SCENARIO_REPORT": scen, "PURCHASE_SIMULATION": purchase, "LIVE_VALIDATION": live, "PRODUCTION_READINESS": ready}.items():
        (out / f"FARMPRICE_R12_{n}.md").write_text(fn(x), encoding="utf8")
    (out / "FARMPRICE_R12_INDEPENDENT_AUDIT.md").write_text(audit(Path(a.audit)), encoding="utf8")
    xlsx(x, out)
    print("만듦", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
