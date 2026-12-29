"""조건부 시나리오: 오늘 상태에서 시장의 한 부분을 바꾸고 기준선과 견준다. 예측이 아니며 일어날 확률을 매기지 않는다.

    python scripts/research/r11/scenario11.py --origin 2026-12-28    # scenario11.csv(요약), scenario11_path.csv(달마다)

충격 크기의 근거를 함께 적는다. 관측 = 자료에서 잰 크기, 추정 = 회귀로 얻은 크기, 가정 = 연구자가 정한 크기.
같은 난수로 기준선과 시나리오를 돌리므로 차이는 충격 때문이다. 열여덟 달 안에서 잰다.
시작·지속은 중앙값 차이가 1%를 넘는 달, 회복은 그 뒤로 끝까지 차이가 가장 큰 변화의 4분의 1(적어도 1%) 안에 머무는 첫 달. 끝 달이 가장 크면 still_growing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import onion11 as O
import onionfc11 as F
import pork11 as P

H, PATHS = 18, 1500
FXP = 1.1   # 환율 1% → 원화 수입 단가 1~1.4%(fx11.csv). 계약 통화가 달러라 거의 그대로 옮겨진다
RECESSION, PROMO, HOLIDAY = -0.05, 0.03, 0.03


def onion() -> dict:
    s = {f"환율 {x:+d}%": ({"cost_fx": np.log1p(x / 100) * FXP}, "추정(환율→단가) + 가정(물량 탄력성 1, 계속 이어짐)") for x in (5, 10, 20, -5, -10, -20)}
    s |= {"국제 유가 급등(+50%)": ({"cost_fx": 0.03}, "가정: 운임을 거쳐 수입 단가 3%. 저장 전기료 몫은 자료가 없어 뺌"), "생산량 10% 감소": ({"q_new": -0.105}, "관측: 단수 편차의 하위 10%가 -9%"), "생산량 15% 증가": ({"q_new": 0.14}, "관측: 단수 편차의 상위 10%가 +16%"),
          "재고 30% 급감(부패)": ({"stock": np.log(0.7)}, "가정"), "저장업체 동시 출고": ({"release": 1.0}, "가정: 누적 출고율 로짓 +1(예: 40% → 64%). 관측된 가장 큰 편차는 약 +0.35"), "저장업체 출하 지연": ({"release": -0.7}, "가정: 누적 출고율 로짓 -0.7"),
          "폭염(단수 -9%)": ({"q_new": -0.09}, "관측: 단수 편차 하위 10%. 폭염만의 몫은 따로 못 잼"), "폭우(단수 -9%, 부패 10%)": ({"q_new": -0.09, "stock": -0.1}, "관측 + 가정"), "가뭄(단수 -14%)": ({"q_new": -0.147}, "관측: 단수 편차 하위 5%. 가뭄만의 몫은 따로 못 잼"), "냉해(단수 -16%)": ({"q_new": -0.174}, "관측: 1995년 뒤 가장 나빴던 2012년"),
          "수입 급증(2배)": ({"imports": np.log(2)}, "가정"), "수입 급감(절반)": ({"imports": -np.log(2)}, "가정"), "정부 비축 3만 톤 방출(1~3월)": ({"gov": {1: 10, 2: 10, 3: 10}}, "가정: 과거 방출 기록은 500~3,600톤이라 큰 편"),
          "소비 침체": ({"demand": RECESSION}, "가정: 같은 물량에 값 5% 낮게"), "명절 수요(2월, 9월)": ({"demand_m": {2: HOLIDAY, 9: HOLIDAY}}, "가정"), "대규모 할인 행사(1월)": ({"demand_m": {1: PROMO}}, "가정: 그달 산지 수요 3%"),
          "복합(생산 -10%, 환율 +10%, 소비 침체)": ({"q_new": -0.105, "cost_fx": np.log(1.1) * FXP, "demand": RECESSION}, "위의 합")}
    return s


def pork() -> dict:
    s = {f"환율 {x:+d}%": ({"cost_fx": np.log1p(x / 100) * FXP}, "추정(환율→단가, 여섯 달에 걸쳐 사라짐) + 가정(주문 탄력성)") for x in (5, 10, 20, -5, -10, -20)}
    s |= {"국제 유가 급등(+50%)": ({"cost_fx": 0.03}, "가정: 운임을 거쳐 수입 단가 3%"), "사료값 20% 상승": ({"herd_path": -0.02}, "추정: 이익이 10% 줄면 모돈 1년 뒤 -0.9%(불확실). 열 달 뒤부터 출하 2% 감소"), "생산량 10% 감소": ({"herd": -0.105}, "가정"), "생산량 10% 증가": ({"herd": 0.095}, "가정"), "재고 30% 급감": ({"stock": np.log(0.7)}, "가정"),
          "유통업체 재고 동시 방출(재고 +30%)": ({"stock": np.log(1.3)}, "가정: 창고에 30%가 더 쌓여 풀리는 상황"), "농가 출하 지연(두 달)": ({"standstill": {1: 0.15, 2: 0.10}}, "가정: 두 달 15%·10% 덜 내고 뒤에 나옴"), "폭염(여름 출하 8% 감소)": ({"standstill_m": {7: 0.08, 8: 0.08}}, "가정: 월보의 '더위로 출하가 늦어진다'에서 방향만"), "폭우·냉해": ({"standstill": {1: 0.03}}, "가정: 이동 차질 3%. 양돈은 실내라 작게 둠"),
          "전염병 이동제한(첫 달 -30%)": ({"standstill": {1: 0.30}}, "가정: 한 달 이동제한, 뒤에 밀려 나옴"), "전염병 대규모 살처분(-26%)": ({"herd": np.log(0.74)}, "관측: 2011년 1~6월 하루 도축이 평년보다 14~39% 적었음(평년을 잡는 해에 따라 다름)"), "수입 급증(+34%)": ({"imports": 0.294}, "관측: 월 수입 변화 상위 5%"), "수입 급감(-23%)": ({"imports": -0.266}, "관측: 하위 5%"),
          "소비 침체": ({"demand": RECESSION}, "가정"), "명절 수요(설·추석 달)": ({"demand_m": {2: HOLIDAY, 9: HOLIDAY}}, "가정: 2027년 2월과 9월"), "대규모 할인 행사(1월)": ({"demand_m": {1: PROMO}}, "가정"), "복합(출하 -10%, 환율 +10%, 소비 침체)": ({"herd": -0.105, "cost_fx": np.log(1.1) * FXP, "demand": RECESSION}, "위의 합")}
    return s


def med(r, n):
    return np.median(r[n], axis=0)


def summarize(item, name, why, base, r, months) -> tuple[dict, list]:
    b, v = med(base, "price"), med(r, "price")
    d = np.expm1(v - b) * 100
    big = np.abs(d) >= 1
    i, up, dn = int(np.argmax(np.abs(d))), int(np.argmax(d)), int(np.argmin(d))
    first = int(np.argmax(big)) + 1 if big.any() else None
    lim = max(1.0, abs(d[i]) / 4)
    after = [t for t in range(i, len(d)) if (np.abs(d[t:]) < lim).all()] if big.any() else []
    tot = lambda x: med(x, "release") + med(x, "fresh") + med(x, "imports") + med(x, "gov") if item == "onion" else med(x, "use")
    q, q0 = tot(r), tot(base)
    own = (lambda x: med(x, "release")) if item == "onion" else (lambda x: med(x, "kill"))
    act = np.divide(own(r) - own(base), np.maximum(own(base), 1e-9)) * 100
    use6 = (q[:6].sum() / q0[:6].sum() - 1) * 100
    row = {"item": {"onion": "양파", "pork": "돼지"}[item], "scenario": name, "basis": why, "peak_change_pct": d[i], "peak_change_won": np.exp(v[i]) - np.exp(b[i]), "peak_month": months[i], "avg6_change_pct": d[:6].mean(), "month1_change_pct": d[0], "max_up_pct": max(d[up], 0.0), "max_up_month": months[up] if d[up] >= 1 else None, "max_down_pct": min(d[dn], 0.0), "max_down_month": months[dn] if d[dn] <= -1 else None, "still_growing": bool(big.any() and i == len(d) - 1), "onset_months": first, "months_over_1pct": int(big.sum()), "recovery_months": after[0] - i if after else None,
           "max_price": np.exp(v.max()), "min_price": np.exp(v.min()), "supply_use_6m_pct": use6, "stock_change_3m_pct": (med(r, "stock")[2] / max(med(base, "stock")[2], 1e-9) - 1) * 100, "imports_6m_pct": (med(r, "imports")[:6].sum() / med(base, "imports")[:6].sum() - 1) * 100, "shipper_first3_pct": float(np.mean(act[:3])),
           "related": "계산하지 않음(다른 품목으로 옮겨 가는 크기를 믿을 만하게 재지 못함)"}
    path = [{"item": row["item"], "scenario": name, "month": months[t], "price_base": np.exp(b[t]), "price": np.exp(v[t]), "change_pct": d[t], "low80": np.exp(np.quantile(r["price"][:, t], 0.1)), "high80": np.exp(np.quantile(r["price"][:, t], 0.9)), "stock": med(r, "stock")[t], "imports": med(r, "imports")[t], "shipment": own(r)[t], "use": q[t]} for t in range(len(d))]
    return row, path


def run(origin: pd.Timestamp, paths=PATHS) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = origin.to_period("M")
    months = [str(m + t) for t in range(1, H + 1)]
    so, po = F.state_at(origin), F.params_at(origin, rho=0.8, kappa=0.3)
    sp, pp = P.state_at(origin, H), P.params_at(origin)
    rows, path = [], []
    for item, sc, go in (("onion", onion(), lambda k: O.simulate(so, po, H, paths=paths, firms=20, seed=11, shock=k)), ("pork", pork(), lambda k: P.simulate(sp, pp, H, paths=paths, seed=11, shock=k))):
        base = go({})
        r, p = summarize(item, "기준선", "충격 없음", base, base, months)
        rows.append(r)
        path += p
        for n, (k, why) in sc.items():
            a, b = summarize(item, n, why, base, go(k), months)
            rows.append(a)
            path += b
    return pd.DataFrame(rows), pd.DataFrame(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", default="2026-12-28")
    a = ap.parse_args()
    t, p = run(pd.Timestamp(a.origin))
    t.to_csv(D.W / "r11/scenario11.csv", index=False)
    p.to_csv(D.W / "r11/scenario11_path.csv", index=False)
    print(t.drop(columns=["basis", "related"]).round(1).to_string())
